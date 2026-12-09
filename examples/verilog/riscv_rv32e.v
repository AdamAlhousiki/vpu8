// ============================================================================
// H264-RV32: Resonant Bit-Serial 32-Bit RISC-V (RV32E) Processor Core
// ============================================================================
// Reference synthesizable Verilog-2001 description of the exact resonant
// bit-serial RV32E microarchitecture compiled to 640x480 Main Profile L4.1
// H.264 video bitstreams (vpu8/riscv/core.py).
//
// Architectural Highlights:
//   - Full RV32E integer ISA (32-bit datapath, 16 registers x0..x15):
//       LUI, AUIPC, JAL, JALR,
//       BEQ, BNE, BLT, BGE, BLTU, BGEU,
//       LW, SW,
//       ADDI, SLTI, SLTIU, XORI, ORI, ANDI, SLLI, SRLI, SRAI,
//       ADD, SUB, SLL, SLT, SLTU, XOR, SRL, SRA, OR, AND,
//       EBREAK, ECALL.
//   - Period-32 Resonant Synchronization (free-running 5-bit counter T):
//       * 32 x 32-bit unified RAM rotates unconditionally every tick
//         (RAM[0..30] <= RAM[1..31]); in H.264, these 992 bits use FREE
//         motion-vector copies with ZERO NOR gates. Only RAM[31] has a
//         32-bit writeback mux (for SW). At tick T, RAM[0] is always word T.
//       * 15 x 32-bit registers X1..X15 rotate right unconditionally by 1 bit
//         every tick (X[r][0..30] <= X[r][1..31]); in H.264, these 465 bits
//         use FREE motion-vector copies with ZERO NOR gates. Only the 15 MSBs
//         X[r][31] have 1-bit writeback muxes. At tick T, X[r][0] is always
//         bit T of register xr.
//       * 5-bit parallel word PC (PC = {25'b0, pc_w, 2'b00}) computes PC+4
//         and BRANCH/JAL targets in parallel, avoiding any branch delay pass.
//   - 8-state one-hot FSM:
//       FETCH -> WAIT0_EXEC -> EXEC (T=0..31) -> [SHIFT | MEM_WAIT -> WAIT0_WB -> WB] -> FETCH
//       FETCH (EBREAK/ECALL) -> HALT
// ============================================================================
module riscv_rv32e (
    input  wire        clk,
    input  wire        rst,
    output wire [31:0] pc_out,
    output wire [31:0] ir_out,
    output wire [4:0]  t_out,
    output wire [7:0]  state_out,
    output wire        halted_out
);
    // ------------------------------------------------------------------------
    // One-Hot FSM State Encoding
    // ------------------------------------------------------------------------
    localparam [7:0] S_FETCH      = 8'b0000_0001;
    localparam [7:0] S_WAIT0_EXEC = 8'b0000_0010;
    localparam [7:0] S_EXEC       = 8'b0000_0100;
    localparam [7:0] S_SHIFT      = 8'b0000_1000;
    localparam [7:0] S_MEM_WAIT   = 8'b0001_0000;
    localparam [7:0] S_WAIT0_WB   = 8'b0010_0000;
    localparam [7:0] S_WB         = 8'b0100_0000;
    localparam [7:0] S_HALT       = 8'b1000_0000;

    // ------------------------------------------------------------------------
    // Persistent Architectural State (1,595 bits in H.264 silicon)
    // ------------------------------------------------------------------------
    reg [31:0] ram [0:31];   // 32 x 32-bit unified RAM (1,024 bits; 992 free-rotated)
    reg [31:0] xreg [1:15];  // 15 x 32-bit registers x1..x15 (480 bits; 465 free-rotated)
    reg [31:0] ir;           // Parallel instruction register
    reg [31:0] mem_buf;      // Load/store, shifter, and SLT writeback buffer
    reg [4:0]  t_cnt;        // Free-running period-32 resonant phase counter
    reg [4:0]  pc_w;         // Word-aligned PC (byte PC = {25'b0, pc_w, 2'b00})
    reg [4:0]  aux5;         // Shared 5-bit shift counter / memory & JALR word addr
    reg        carry;        // 1-bit serial ALU adder carry flip-flop
    reg        eq_acc;       // 1-bit equality accumulator for BEQ/BNE
    reg        halted;       // 1-bit halt flag set on EBREAK/ECALL
    reg [7:0]  state;        // One-hot FSM register

    assign pc_out     = {25'b0, pc_w, 2'b00};
    assign ir_out     = ir;
    assign t_out      = t_cnt;
    assign state_out  = state;
    assign halted_out = halted;

    // ------------------------------------------------------------------------
    // Instruction Decode (from IR[6:2], funct3 = IR[14:12], funct7[5] = IR[30])
    // ------------------------------------------------------------------------
    wire [4:0] op5    = ir[6:2];
    wire [2:0] funct3 = ir[14:12];
    wire       f7_5   = ir[30];
    wire [3:0] rd     = ir[10:7];
    wire [3:0] rs1    = ir[18:15];
    wire [3:0] rs2    = ir[23:20];

    wire is_lui    = (op5 == 5'b01101); // 0x37
    wire is_auipc  = (op5 == 5'b00101); // 0x17
    wire is_jal    = (op5 == 5'b11011); // 0x6F
    wire is_jalr   = (op5 == 5'b11001); // 0x67
    wire is_branch = (op5 == 5'b11000); // 0x63
    wire is_load   = (op5 == 5'b00000); // 0x03
    wire is_store  = (op5 == 5'b01000); // 0x23
    wire is_op_imm = (op5 == 5'b00100); // 0x13
    wire is_op_reg = (op5 == 5'b01100); // 0x33

    wire is_u_type  = is_lui | is_auipc;
    wire is_alu_op  = is_op_imm | is_op_reg;
    wire is_jal_any = is_jal | is_jalr;
    wire is_mem     = is_load | is_store;

    wire is_shift      = is_alu_op & ((funct3 == 3'd1) | (funct3 == 3'd5));
    wire is_shift_left = (funct3 == 3'd1);
    wire is_sra        = (funct3 == 3'd5) & f7_5;
    wire is_slt_any    = is_alu_op & ((funct3 == 3'd2) | (funct3 == 3'd3));
    wire is_xor        = is_alu_op & (funct3 == 3'd4);
    wire is_or         = is_alu_op & (funct3 == 3'd6);
    wire is_and        = is_alu_op & (funct3 == 3'd7);
    wire is_sub_alu    = (is_op_reg & (funct3 == 3'd0) & f7_5) | is_slt_any | is_branch;

    wire writes_rd_in_exec = is_u_type | is_jal_any | (is_alu_op & ~is_shift & ~is_slt_any);
    wire fetched_is_sys    = (ram[0][6:2] == 5'b11100); // 0x73 (EBREAK / ECALL)

    // ------------------------------------------------------------------------
    // Bit-Serial Register File Readout (bit T is always at xreg[r][0])
    // ------------------------------------------------------------------------
    reg rs1_bit, rs2_bit;
    always @(*) begin
        case (rs1)
            4'd0:  rs1_bit = 1'b0;
            4'd1:  rs1_bit = xreg[1][0];
            4'd2:  rs1_bit = xreg[2][0];
            4'd3:  rs1_bit = xreg[3][0];
            4'd4:  rs1_bit = xreg[4][0];
            4'd5:  rs1_bit = xreg[5][0];
            4'd6:  rs1_bit = xreg[6][0];
            4'd7:  rs1_bit = xreg[7][0];
            4'd8:  rs1_bit = xreg[8][0];
            4'd9:  rs1_bit = xreg[9][0];
            4'd10: rs1_bit = xreg[10][0];
            4'd11: rs1_bit = xreg[11][0];
            4'd12: rs1_bit = xreg[12][0];
            4'd13: rs1_bit = xreg[13][0];
            4'd14: rs1_bit = xreg[14][0];
            4'd15: rs1_bit = xreg[15][0];
        endcase
        case (rs2)
            4'd0:  rs2_bit = 1'b0;
            4'd1:  rs2_bit = xreg[1][0];
            4'd2:  rs2_bit = xreg[2][0];
            4'd3:  rs2_bit = xreg[3][0];
            4'd4:  rs2_bit = xreg[4][0];
            4'd5:  rs2_bit = xreg[5][0];
            4'd6:  rs2_bit = xreg[6][0];
            4'd7:  rs2_bit = xreg[7][0];
            4'd8:  rs2_bit = xreg[8][0];
            4'd9:  rs2_bit = xreg[9][0];
            4'd10: rs2_bit = xreg[10][0];
            4'd11: rs2_bit = xreg[11][0];
            4'd12: rs2_bit = xreg[12][0];
            4'd13: rs2_bit = xreg[13][0];
            4'd14: rs2_bit = xreg[14][0];
            4'd15: rs2_bit = xreg[15][0];
        endcase
    end

    // ------------------------------------------------------------------------
    // Bit-Serial Immediate Generator at Phase T (I / S / U formats)
    // ------------------------------------------------------------------------
    wire [31:0] imm_i_vec = {{20{ir[31]}}, ir[31:20]};
    wire [31:0] imm_s_vec = {{20{ir[31]}}, ir[31:25], ir[11:7]};
    wire [31:0] imm_u_vec = {ir[31:12], 12'b0};

    wire imm_bit = is_u_type ? imm_u_vec[t_cnt] :
                   is_store  ? imm_s_vec[t_cnt] :
                               imm_i_vec[t_cnt];

    // ------------------------------------------------------------------------
    // 5-Bit Parallel PC Target Adders & Bit-Serial PC / PC+4 Readout
    // ------------------------------------------------------------------------
    wire [5:0]  pc_w_inc_full = {1'b0, pc_w} + 6'd1;
    wire [4:0]  pc_w_inc      = pc_w_inc_full[4:0];
    wire [31:0] pc_vec        = {25'b0, pc_w, 2'b00};
    wire [31:0] pc_plus4_vec  = {24'b0, pc_w_inc_full, 2'b00};
    wire        pc_bit        = pc_vec[t_cnt];
    wire        pc_plus4_bit  = pc_plus4_vec[t_cnt];

    wire [4:0] imm_b_w = {ir[26], ir[25], ir[11], ir[10], ir[9]};
    wire [4:0] imm_j_w = ir[26:22];
    wire [4:0] pc_w_bj = pc_w + (is_jal ? imm_j_w : imm_b_w);

    // ------------------------------------------------------------------------
    // 1-Bit Serial 32-Bit ALU & Exact Signed/Unsigned Comparison
    // ------------------------------------------------------------------------
    wire use_imm = is_op_imm | is_load | is_store | is_u_type | is_jalr;
    wire alu_a   = is_auipc ? pc_bit : (is_lui ? 1'b0 : rs1_bit);
    wire alu_b   = use_imm  ? imm_bit : rs2_bit;
    wire b_eff   = alu_b ^ is_sub_alu;
    wire cin     = (t_cnt == 5'd0) ? is_sub_alu : carry;
    wire cout, sum_bit;
    assign {cout, sum_bit} = alu_a + b_eff + cin;

    wire ab_diff   = rs1_bit ^ alu_b;
    wire eq_next   = ((t_cnt == 5'd0) ? 1'b1 : eq_acc) & ~ab_diff;
    wire ltu_final = ~cout;
    wire lt_final  = ab_diff ? rs1_bit : ~cout;
    wire slt_res   = (funct3 == 3'd3) ? ltu_final : lt_final;

    reg br_cond;
    always @(*) begin
        case (funct3)
            3'd0: br_cond =  eq_next;   // BEQ
            3'd1: br_cond = ~eq_next;   // BNE
            3'd4: br_cond =  lt_final;  // BLT
            3'd5: br_cond = ~lt_final;  // BGE
            3'd6: br_cond =  ltu_final; // BLTU
            3'd7: br_cond = ~ltu_final; // BGEU
            default: br_cond = 1'b0;
        endcase
    end
    wire take_branch = is_branch & br_cond;

    wire exec_wb_bit = is_jal_any ? pc_plus4_bit :
                       is_xor     ? (rs1_bit ^ alu_b) :
                       is_or      ? (rs1_bit | alu_b) :
                       is_and     ? (rs1_bit & alu_b) :
                                    sum_bit;
    wire wb_bit = (state == S_WB) ? mem_buf[0] : exec_wb_bit;

    // ------------------------------------------------------------------------
    // Control Strobes
    // ------------------------------------------------------------------------
    wire t_is_31    = (t_cnt == 5'd31);
    wire fetch_hit  = (state == S_FETCH) & (t_cnt == pc_w);
    wire fetch_ok   = fetch_hit & ~fetched_is_sys;
    wire fetch_halt = fetch_hit &  fetched_is_sys;
    wire exec_done  = (state == S_EXEC) & t_is_31;
    wire shift_done = (state == S_SHIFT) & (aux5 == 5'd1);
    wire mem_hit    = (state == S_MEM_WAIT) & (t_cnt == aux5);
    wire do_sw      = mem_hit & is_store;
    wire do_lw      = mem_hit & is_load;
    wire do_reg_wb  = ((state == S_EXEC) & writes_rd_in_exec) | (state == S_WB);

    // ------------------------------------------------------------------------
    // Sequential State Update
    // ------------------------------------------------------------------------
    integer w, r;
    always @(posedge clk) begin
        if (rst) begin
            t_cnt  <= 5'd0;
            pc_w   <= 5'd0;
            ir     <= 32'd0;
            mem_buf <= 32'd0;
            aux5   <= 5'd0;
            carry  <= 1'b0;
            eq_acc <= 1'b0;
            halted <= 1'b0;
            state  <= S_FETCH;
            for (r = 1; r <= 15; r = r + 1)
                xreg[r] <= 32'd0;
        end else begin
            // 1. Free-running resonant counter
            t_cnt <= t_cnt + 5'd1;

            // 2. Unified 32 x 32-bit RAM rotation + single SW writeback mux
            for (w = 0; w < 31; w = w + 1)
                ram[w] <= ram[w + 1];
            ram[31] <= do_sw ? mem_buf : ram[0];

            // 3. 15 x 32-bit register file bit-serial rotation + 15 MSB writeback muxes
            for (r = 1; r <= 15; r = r + 1) begin
                xreg[r][30:0] <= xreg[r][31:1];
                xreg[r][31]   <= (do_reg_wb && (rd == r[3:0])) ? wb_bit : xreg[r][0];
            end

            // 4. Instruction latch
            if (fetch_hit)
                ir <= ram[0];

            // 5. ALU flags & halt
            carry  <= cout;
            eq_acc <= eq_next;
            if (fetch_halt)
                halted <= 1'b1;

            // 6. MEM_BUF (parallel LW, SLT result, SW/shift serial capture, barrel shift, WB drain)
            if (do_lw)
                mem_buf <= ram[0];
            else if (exec_done && is_slt_any)
                mem_buf <= {31'b0, slt_res};
            else if (state == S_SHIFT && is_shift_left)
                mem_buf <= {mem_buf[30:0], 1'b0};
            else if (state == S_SHIFT && !is_shift_left)
                mem_buf <= {(is_sra ? mem_buf[31] : 1'b0), mem_buf[31:1]};
            else if (state == S_WB)
                mem_buf <= {1'b0, mem_buf[31:1]};
            else if (state == S_EXEC && (is_store || is_shift))
                mem_buf <= {(is_store ? rs2_bit : rs1_bit), mem_buf[31:1]};

            // 7. AUX5 (shamt at T=0..4, mem/JALR word addr at T=2..6, decrement in S_SHIFT)
            if (state == S_SHIFT) begin
                aux5 <= aux5 - 5'd1;
            end else if (state == S_EXEC) begin
                if (is_shift && t_cnt < 5'd5)
                    aux5[t_cnt] <= alu_b;
                if ((is_mem || is_jalr) && t_cnt >= 5'd2 && t_cnt <= 5'd6)
                    aux5[t_cnt - 5'd2] <= sum_bit;
            end

            // 8. PC update at end of S_EXEC
            if (exec_done) begin
                if (is_jalr)
                    pc_w <= aux5;
                else if (is_jal || take_branch)
                    pc_w <= pc_w_bj;
                else
                    pc_w <= pc_w_inc;
            end

            // 9. One-hot FSM transition
            case (state)
                S_FETCH: begin
                    if (fetch_halt)
                        state <= S_HALT;
                    else if (fetch_ok)
                        state <= t_is_31 ? S_EXEC : S_WAIT0_EXEC;
                end
                S_WAIT0_EXEC: begin
                    if (t_is_31)
                        state <= S_EXEC;
                end
                S_EXEC: begin
                    if (t_is_31) begin
                        if (is_slt_any)
                            state <= S_WB;
                        else if (is_shift)
                            state <= (aux5 == 5'd0) ? S_WB : S_SHIFT;
                        else if (is_mem)
                            state <= S_MEM_WAIT;
                        else
                            state <= S_FETCH;
                    end
                end
                S_SHIFT: begin
                    if (shift_done)
                        state <= t_is_31 ? S_WB : S_WAIT0_WB;
                end
                S_MEM_WAIT: begin
                    if (do_sw)
                        state <= S_FETCH;
                    else if (do_lw)
                        state <= t_is_31 ? S_WB : S_WAIT0_WB;
                end
                S_WAIT0_WB: begin
                    if (t_is_31)
                        state <= S_WB;
                end
                S_WB: begin
                    if (t_is_31)
                        state <= S_FETCH;
                end
                S_HALT: begin
                    state <= S_HALT;
                end
                default: state <= S_FETCH;
            endcase
        end
    end
endmodule
