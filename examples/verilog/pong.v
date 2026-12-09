// Playable Pong Console in Synthesizable Verilog for H.264 Silicon!
// Live controller buttons (p1_up, p1_dn, p2_up, p2_dn, ai_en, rst) are injected
// every tick via Frame 1 trailing I_PCM macroblocks!
//
// Playfield: x in 0..31, y in 0..15
// Left paddle  (P1): x = 1,  y in p1_y .. p1_y + 3 (p1_y in 0..12)
// Right paddle (P2): x = 30, y in p2_y .. p2_y + 3 (p2_y in 0..12)
module pong (
    input            clk,
    input            p1_up,
    input            p1_dn,
    input            p2_up,
    input            p2_dn,
    input            ai_en,
    input            rst,
    output reg [4:0] bx   = 5'd16,  // ball x: 0..31
    output reg [3:0] by   = 4'd7,   // ball y: 0..15
    output reg       vx   = 1'b0,   // 0 = right (+1), 1 = left (-1)
    output reg       vy   = 1'b0,   // 0 = down (+1), 1 = up (-1)
    output reg [3:0] p1_y = 4'd6,   // left paddle top y: 0..12
    output reg [3:0] p2_y = 4'd6,   // right paddle top y: 0..12
    output reg [3:0] s1   = 4'd0,   // player 1 score: 0..9
    output reg [3:0] s2   = 4'd0,   // player 2 score: 0..9
    output reg [6:0] seg1,          // 7-segment display for s1
    output reg [6:0] seg2           // 7-segment display for s2
);
    // Paddle hit detection (p1_y, p2_y <= 12 so +3 never overflows 4 bits)
    wire p1_hit = (by >= p1_y) && (by <= p1_y + 4'd3);
    wire p2_hit = (by >= p2_y) && (by <= p2_y + 4'd3);

    // P2 AI tracking or manual 2-player control
    wire p2_want_up = ai_en ? (by < p2_y + 4'd1) : p2_up;
    wire p2_want_dn = ai_en ? (by > p2_y + 4'd2) : p2_dn;

    always @(posedge clk) begin
        if (rst) begin
            bx   <= 5'd16;
            by   <= 4'd7;
            vx   <= 1'b0;
            vy   <= 1'b0;
            p1_y <= 4'd6;
            p2_y <= 4'd6;
            s1   <= 4'd0;
            s2   <= 4'd0;
        end else begin
            // --- Player 1 paddle ---
            if (p1_up && !p1_dn && (p1_y > 4'd0))
                p1_y <= p1_y - 4'd1;
            else if (p1_dn && !p1_up && (p1_y < 4'd12))
                p1_y <= p1_y + 4'd1;

            // --- Player 2 / AI paddle ---
            if (p2_want_up && !p2_want_dn && (p2_y > 4'd0))
                p2_y <= p2_y - 4'd1;
            else if (p2_want_dn && !p2_want_up && (p2_y < 4'd12))
                p2_y <= p2_y + 4'd1;

            // --- Ball physics & scoring ---
            if (bx == 5'd0) begin
                // Missed left paddle -> Player 2 scores, serve right from (16, 7)
                s2 <= (s2 == 4'd9) ? 4'd0 : (s2 + 4'd1);
                bx <= 5'd16;
                by <= 4'd7;
                vx <= 1'b0;
            end else if (bx == 5'd31) begin
                // Missed right paddle -> Player 1 scores, serve left from (15, 7)
                s1 <= (s1 == 4'd9) ? 4'd0 : (s1 + 4'd1);
                bx <= 5'd15;
                by <= 4'd7;
                vx <= 1'b1;
            end else begin
                // Vertical wall bounce
                if ((by == 4'd0) && (vy == 1'b1)) begin
                    vy <= 1'b0;
                    by <= 4'd1;
                end else if ((by == 4'd15) && (vy == 1'b0)) begin
                    vy <= 1'b1;
                    by <= 4'd14;
                end else begin
                    by <= vy ? (by - 4'd1) : (by + 4'd1);
                end

                // Horizontal paddle bounce or free flight
                if ((bx == 5'd1) && (vx == 1'b1) && p1_hit) begin
                    vx <= 1'b0;
                    bx <= 5'd2;
                end else if ((bx == 5'd30) && (vx == 1'b0) && p2_hit) begin
                    vx <= 1'b1;
                    bx <= 5'd29;
                end else begin
                    bx <= vx ? (bx - 5'd1) : (bx + 5'd1);
                end
            end
        end
    end

    // Combinational 7-segment decoders for scores s1 and s2
    always @(*) begin
        case (s1)
            4'd0:    seg1 = 7'b0111111;
            4'd1:    seg1 = 7'b0000110;
            4'd2:    seg1 = 7'b1011011;
            4'd3:    seg1 = 7'b1001111;
            4'd4:    seg1 = 7'b1100110;
            4'd5:    seg1 = 7'b1101101;
            4'd6:    seg1 = 7'b1111101;
            4'd7:    seg1 = 7'b0000111;
            4'd8:    seg1 = 7'b1111111;
            4'd9:    seg1 = 7'b1101111;
            default: seg1 = 7'b0000000;
        endcase
    end

    always @(*) begin
        case (s2)
            4'd0:    seg2 = 7'b0111111;
            4'd1:    seg2 = 7'b0000110;
            4'd2:    seg2 = 7'b1011011;
            4'd3:    seg2 = 7'b1001111;
            4'd4:    seg2 = 7'b1100110;
            4'd5:    seg2 = 7'b1101101;
            4'd6:    seg2 = 7'b1111101;
            4'd7:    seg2 = 7'b0000111;
            4'd8:    seg2 = 7'b1111111;
            4'd9:    seg2 = 7'b1101111;
            default: seg2 = 7'b0000000;
        endcase
    end
endmodule
