// BCD 0..9 Counter with Combinational 7-Segment Decoder
// Compiles directly to pure NOR/NOT gates in H.264 B-slice silicon!
//
// 7-segment active-high bit mapping (LSB first):
//   seg[0] = a (top)
//   seg[1] = b (top-right)
//   seg[2] = c (bottom-right)
//   seg[3] = d (bottom)
//   seg[4] = e (bottom-left)
//   seg[5] = f (top-left)
//   seg[6] = g (middle)
module counter_7seg (
    input            clk,
    output reg [3:0] count = 4'd0,
    output reg [6:0] seg
);
    always @(posedge clk) begin
        if (count == 4'd9)
            count <= 4'd0;
        else
            count <= count + 4'd1;
    end

    always @(*) begin
        case (count)
            4'd0:    seg = 7'b0111111; // 0: a b c d e f
            4'd1:    seg = 7'b0000110; // 1: b c
            4'd2:    seg = 7'b1011011; // 2: a b d e g
            4'd3:    seg = 7'b1001111; // 3: a b c d g
            4'd4:    seg = 7'b1100110; // 4: b c f g
            4'd5:    seg = 7'b1101101; // 5: a c d f g
            4'd6:    seg = 7'b1111101; // 6: a c d e f g
            4'd7:    seg = 7'b0000111; // 7: a b c
            4'd8:    seg = 7'b1111111; // 8: a b c d e f g
            4'd9:    seg = 7'b1101111; // 9: a b c d f g
            default: seg = 7'b0000000;
        endcase
    end
endmodule
