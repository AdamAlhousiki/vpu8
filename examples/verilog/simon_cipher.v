// 16-bit Simon-Style Feistel Block Cipher Round Engine
// Executes one full cryptographic Feistel round + key schedule update per H.264 tick!
//
// Round function on 8-bit halves:
//   f(x) = (ROL1(x) & ROL2(x)) ^ ROL3(x)
//   left_next  = right ^ f(left) ^ round_key
//   right_next = left
module simon_cipher (
    input            clk,
    output reg [7:0] left      = 8'hA5,
    output reg [7:0] right     = 8'h3C,
    output reg [7:0] round_key = 8'h6B,
    output reg [3:0] round     = 4'd0
);
    wire [7:0] rol1  = {left[6:0], left[7]};
    wire [7:0] rol2  = {left[5:0], left[7:6]};
    wire [7:0] rol3  = {left[4:0], left[7:5]};
    wire [7:0] f_out = (rol1 & rol2) ^ rol3;

    wire [7:0] k_ror3 = {round_key[2:0], round_key[7:3]};
    wire [7:0] k_ror1 = {k_ror3[0], k_ror3[7:1]};
    wire [7:0] k_next = round_key ^ k_ror3 ^ k_ror1 ^ {4'b0000, round} ^ 8'h5A;

    always @(posedge clk) begin
        left      <= right ^ f_out ^ round_key;
        right     <= left;
        round_key <= k_next;
        round     <= round + 4'd1;
    end
endmodule
