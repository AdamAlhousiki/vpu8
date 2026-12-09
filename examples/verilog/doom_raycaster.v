// =============================================================================
// H264-DOOM: 24-Column Parallel Hardware 3D Raycaster ("Wolfenstein / Mini-DOOM")
// =============================================================================
// Reference RTL documenting the exact sequential NOT/NOR architecture compiled
// by `vpu8/doom/core.py` into a 2-frame DPB H.264 video bitstream (480x320,
// loop_frames = 32, 6 live I_PCM input pins in 2 trailing macroblocks).
//
// Coordinate & Fixed-Point Format:
//   - Q3.4 unsigned player/ray coordinates: px, py, rx[c], ry[c] in 0..127
//       tile index = coord[6:4] (0..7), sub-tile fraction = coord[3:0] (0..15)
//   - 6-bit player angle: ang in 0..63 (5.625 deg/step, 360 deg full circle)
//       turns by +/- 2 (11.25 deg) per 3D frame; 32-entry even-angle LUT `ang[5:1]`
//   - Spawn: (px = 24, py = 24) = (1.5, 1.5), ang = 4 (22.5 deg)
//   - 8x8 Dungeon Map (`map_cell(tx, ty)`):
//       2'd0 = empty corridor
//       2'd1 = crimson DOOM stone/brick wall (full outer perimeter + interior walls)
//       2'd2 = cyan tech-steel pillars (3D landmarks with dual-shaded corners)
//       2'd3 = glowing emerald exit portal wall (visible ahead from spawn!)
//
// 16-Tick Double-Buffered Pipeline (1 complete glitch-free 3D frame every 16 ticks):
//   - step == 0:
//       * Sample 6 live I_PCM buttons: in_fwd, in_back, in_left, in_right, in_fire, in_rst
//       * Update angle (+/- 2), apply wall-sliding + 45-deg corner-safe collision
//         using pre-latched 3-bit signed movement deltas (mdx, mdy), update fire_anim
//       * Launch all 24 rays in parallel from (px_next, py_next) with dist=15, mat=0, shade=0
//   - step == 1..15:
//       * All 24 columns probe the 8x8 dungeon map at current (rx[c][6:4], ry[c][6:4])
//         IN PARALLEL with advancing (rx[c], ry[c]) += ray_lut(ang[5:1], c)
//       * Camera-plane ray vectors bake fish-eye correction directly into (dx, dy)
//         (4-bit signed, range -6..+6 -> constant perpendicular Z step = 5/16 tiles)
//       * First-hit detection uses `mat[c] == 2'd0` as `!done[c]` (zero extra done regs!)
//       * Wall face orientation shading uses `rx[c][4] ^ prev_tx0[c]` (1-bit LSB parity,
//         exact since |dx| <= 6 < 16!)
//       * Pre-latch (mdx, mdy) <= move_lut(ang[5:1]) for zero-latency step-0 movement
//   - step == 15:
//       * Double-buffer latch all 24 completed columns (out_dist, out_mat, out_shade)
//         and player pose (out_px, out_py, out_ang) for tear-free display
// =============================================================================

module doom_raycaster #(
    parameter integer NUM_COLS = 24
) (
    input  wire                    clk,
    input  wire                    in_fwd,    // Live I_PCM pin 0 (W)
    input  wire                    in_back,   // Live I_PCM pin 1 (S)
    input  wire                    in_left,   // Live I_PCM pin 2 (A)
    input  wire                    in_right,  // Live I_PCM pin 3 (D)
    input  wire                    in_fire,   // Live I_PCM pin 4 (F)
    input  wire                    in_rst,    // Live I_PCM pin 5 (R)

    output reg  [4*NUM_COLS-1:0]   out_dist,  // 24 x 4-bit perpendicular hit distance (2..15)
    output reg  [2*NUM_COLS-1:0]   out_mat,   // 24 x 2-bit hit wall material (0..3)
    output reg  [NUM_COLS-1:0]     out_shade, // 24 x 1-bit face shading (0=N/S, 1=E/W)
    output reg  [6:0]              out_px,    // Latched player X (Q3.4)
    output reg  [6:0]              out_py,    // Latched player Y (Q3.4)
    output reg  [5:0]              out_ang,   // Latched player angle (0..63)
    output reg  [1:0]              fire_anim, // Muzzle flash / recoil countdown (3..0)
    output reg  [3:0]              step       // Raymarch pipeline counter (0..15)
);
    localparam [6:0] SPAWN_PX  = 7'd24;  // 1.50 tiles
    localparam [6:0] SPAWN_PY  = 7'd24;  // 1.50 tiles
    localparam [5:0] SPAWN_ANG = 6'd4;   // 22.5 degrees

    // Internal player state & pre-latched 3-bit signed movement deltas
    reg [6:0]        px;
    reg [6:0]        py;
    reg [5:0]        ang;
    reg signed [2:0] mdx;
    reg signed [2:0] mdy;

    // 24 parallel active ray states
    reg [6:0] rx       [0:NUM_COLS-1];
    reg [6:0] ry       [0:NUM_COLS-1];
    reg       prev_tx0 [0:NUM_COLS-1];
    reg [3:0] dist     [0:NUM_COLS-1];
    reg [1:0] mat      [0:NUM_COLS-1];
    reg       shade    [0:NUM_COLS-1];

    // -------------------------------------------------------------------------
    // 8x8 Dungeon Map ROM (perimeter = 1, interior walls/pillars/portal)
    // -------------------------------------------------------------------------
    function [1:0] map_cell;
        input [2:0] tx;
        input [2:0] ty;
        begin
            if (tx == 3'd0 || tx == 3'd7 || ty == 3'd0 || ty == 3'd7)
                map_cell = 2'd1;  // Outer crimson stone perimeter
            else if (tx == 3'd5 && (ty == 3'd2 || ty == 3'd3))
                map_cell = 2'd3;  // Glowing emerald exit portal
            else if (tx == 3'd3 && (ty == 3'd3 || ty == 3'd6))
                map_cell = 2'd2;  // Cyan tech-steel pillars
            else if (ty == 3'd4 && (tx == 3'd2 || tx == 3'd3 || tx == 3'd5))
                map_cell = 2'd1;  // Interior crimson stone alcove & divider
            else
                map_cell = 2'd0;  // Open dungeon corridor
        end
    endfunction

    function is_wall;
        input [2:0] tx;
        input [2:0] ty;
        begin
            is_wall = (map_cell(tx, ty) != 2'd0);
        end
    endfunction

    // -------------------------------------------------------------------------
    // 32-Entry Even-Angle Movement Delta ROM (`ang[5:1]`, range -3..+3)
    // -------------------------------------------------------------------------
    function signed [2:0] move_dx_lut;
        input [4:0] a5;
        case (a5)
            5'd0:  move_dx_lut =  3'sd3;  5'd1:  move_dx_lut =  3'sd3;
            5'd2:  move_dx_lut =  3'sd3;  5'd3:  move_dx_lut =  3'sd2;
            5'd4:  move_dx_lut =  3'sd2;  5'd5:  move_dx_lut =  3'sd2;
            5'd6:  move_dx_lut =  3'sd1;  5'd7:  move_dx_lut =  3'sd1;
            5'd8:  move_dx_lut =  3'sd0;  5'd9:  move_dx_lut = -3'sd1;
            5'd10: move_dx_lut = -3'sd1;  5'd11: move_dx_lut = -3'sd2;
            5'd12: move_dx_lut = -3'sd2;  5'd13: move_dx_lut = -3'sd2;
            5'd14: move_dx_lut = -3'sd3;  5'd15: move_dx_lut = -3'sd3;
            5'd16: move_dx_lut = -3'sd3;  5'd17: move_dx_lut = -3'sd3;
            5'd18: move_dx_lut = -3'sd3;  5'd19: move_dx_lut = -3'sd2;
            5'd20: move_dx_lut = -3'sd2;  5'd21: move_dx_lut = -3'sd2;
            5'd22: move_dx_lut = -3'sd1;  5'd23: move_dx_lut = -3'sd1;
            5'd24: move_dx_lut =  3'sd0;  5'd25: move_dx_lut =  3'sd1;
            5'd26: move_dx_lut =  3'sd1;  5'd27: move_dx_lut =  3'sd2;
            5'd28: move_dx_lut =  3'sd2;  5'd29: move_dx_lut =  3'sd2;
            5'd30: move_dx_lut =  3'sd3;  5'd31: move_dx_lut =  3'sd3;
        endcase
    endfunction

    function signed [2:0] move_dy_lut;
        input [4:0] a5;
        begin
            // sin(theta) = cos(theta - 90 deg) => rotate index by -8 mod 32
            move_dy_lut = move_dx_lut(a5 - 5'd8);
        end
    endfunction

    // -------------------------------------------------------------------------
    // Fish-Eye-Free 24-Column Ray Step Vectors (4-bit signed, range -6..+6)
    // Synthesized as a shared 5-input Shannon mux-tree LUT in `vpu8/doom/core.py`:
    //   cam_x(c) = ((c - 11.5) / 11.5) * tan(34 deg)
    //   ray_dx(a5, c) = round((cos(theta) - sin(theta) * cam_x(c)) * 5)
    //   ray_dy(a5, c) = ray_dx((a5 - 8) & 31, c)
    // -------------------------------------------------------------------------
    // (In the H.264 silicon compiler, all 24 x 8 LUT bits share common subtrees
    //  across the 90-degree rotational symmetry in only ~700 NOR/NOT gates.)
    wire signed [3:0] ray_dx_w [0:NUM_COLS-1];
    wire signed [3:0] ray_dy_w [0:NUM_COLS-1];

    // -------------------------------------------------------------------------
    // Step-0 Player Movement & Wall-Sliding + Corner-Safe Collision Logic
    // -------------------------------------------------------------------------
    wire turn_l = in_left  & ~in_right;
    wire turn_r = in_right & ~in_left;
    wire move_f = in_fwd   & ~in_back;
    wire move_b = in_back  & ~in_fwd;

    wire [5:0] ang_turned = turn_l ? (ang - 6'd2) : (turn_r ? (ang + 6'd2) : ang);
    wire [5:0] ang_step0  = in_rst ? SPAWN_ANG : ang_turned;

    wire signed [6:0] mdx7 = {{4{mdx[2]}}, mdx};
    wire signed [6:0] mdy7 = {{4{mdy[2]}}, mdy};
    wire [6:0] cand_px = move_f ? (px + mdx7) : (move_b ? (px - mdx7) : px);
    wire [6:0] cand_py = move_f ? (py + mdy7) : (move_b ? (py - mdy7) : py);

    wire blk_x  = is_wall(cand_px[6:4], py[6:4]);
    wire blk_y  = is_wall(px[6:4], cand_py[6:4]);
    wire blk_xy = is_wall(cand_px[6:4], cand_py[6:4]);

    wire [6:0] px_step0 = in_rst ? SPAWN_PX : (blk_x ? px : cand_px);
    wire [6:0] py_step0 = in_rst ? SPAWN_PY : ((blk_y | (~blk_x & blk_xy)) ? py : cand_py);

    // -------------------------------------------------------------------------
    // Sequential State Update (1 Clock Tick = 32 H.264 B-Frames at 480x320)
    // -------------------------------------------------------------------------
    integer c;
    reg [1:0] m_now;
    reg       hit_now;
    reg       first_hit;
    reg       shade_now;
    reg [3:0] d_next;
    reg [1:0] m_next;
    reg       s_next;

    initial begin
        step      = 4'd0;
        px        = SPAWN_PX;
        py        = SPAWN_PY;
        ang       = SPAWN_ANG;
        fire_anim = 2'd0;
        mdx       = move_dx_lut(SPAWN_ANG[5:1]);
        mdy       = move_dy_lut(SPAWN_ANG[5:1]);
        out_px    = SPAWN_PX;
        out_py    = SPAWN_PY;
        out_ang   = SPAWN_ANG;
        for (c = 0; c < NUM_COLS; c = c + 1) begin
            rx[c]                     = SPAWN_PX;
            ry[c]                     = SPAWN_PY;
            prev_tx0[c]               = SPAWN_PX[4];
            dist[c]                   = 4'd15;
            mat[c]                    = 2'd0;
            shade[c]                  = 1'b0;
            out_dist[4*c +: 4]        = 4'd15;
            out_mat[2*c +: 2]         = 2'd0;
            out_shade[c]              = 1'b0;
        end
    end

    always @(posedge clk) begin
        step <= step + 4'd1;

        if (step == 4'd0) begin
            // Update player state & launch all 24 rays in parallel
            px  <= px_step0;
            py  <= py_step0;
            ang <= ang_step0;

            if (in_rst) begin
                fire_anim <= 2'd0;
                mdx       <= move_dx_lut(SPAWN_ANG[5:1]);
                mdy       <= move_dy_lut(SPAWN_ANG[5:1]);
            end else begin
                if (in_fire)
                    fire_anim <= 2'd3;
                else if (fire_anim != 2'd0)
                    fire_anim <= fire_anim - 2'd1;
            end

            for (c = 0; c < NUM_COLS; c = c + 1) begin
                rx[c]       <= px_step0;
                ry[c]       <= py_step0;
                prev_tx0[c] <= px_step0[4];
                dist[c]     <= 4'd15;
                mat[c]      <= 2'd0;
                shade[c]    <= 1'b0;
            end
        end else begin
            // Pre-latch movement deltas for the active angle
            mdx <= move_dx_lut(ang[5:1]);
            mdy <= move_dy_lut(ang[5:1]);

            // Parallel 24-column ray march (map probe + coordinate step in parallel!)
            for (c = 0; c < NUM_COLS; c = c + 1) begin
                m_now     = map_cell(rx[c][6:4], ry[c][6:4]);
                hit_now   = (m_now != 2'd0);
                first_hit = (mat[c] == 2'd0) & hit_now;
                shade_now = rx[c][4] ^ prev_tx0[c];

                d_next = first_hit ? step      : dist[c];
                m_next = first_hit ? m_now     : mat[c];
                s_next = first_hit ? shade_now : shade[c];

                dist[c]     <= d_next;
                mat[c]      <= m_next;
                shade[c]    <= s_next;
                prev_tx0[c] <= rx[c][4];
                rx[c]       <= rx[c] + {{3{ray_dx_w[c][3]}}, ray_dx_w[c]};
                ry[c]       <= ry[c] + {{3{ray_dy_w[c][3]}}, ray_dy_w[c]};

                if (step == 4'd15) begin
                    out_dist[4*c +: 4] <= d_next;
                    out_mat[2*c +: 2]  <= m_next;
                    out_shade[c]       <= s_next;
                end
            end

            if (step == 4'd15) begin
                out_px  <= px;
                out_py  <= py;
                out_ang <= ang;
            end
        end
    end
endmodule
