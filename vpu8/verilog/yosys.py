"""Standard Yosys JSON netlist importer (`write_json`) -> NOT/NOR CircuitNetlist."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .netlist import CircuitNetlist, GateBuilder

_DFF_TYPES = {"$_DFF_P_", "$_SDFF_PP0_", "$_SDFF_PP1_", "$_DFFE_PP_"}
_COMB_TYPES = {
    "$_NOT_",
    "$_BUF_",
    "$_NOR_",
    "$_AND_",
    "$_OR_",
    "$_XOR_",
    "$_NAND_",
    "$_XNOR_",
    "$_ANDNOT_",
    "$_ORNOT_",
    "$_MUX_",
}


def _select_module(data: dict[str, Any], module_name: str | None) -> tuple[str, dict[str, Any]]:
    modules = data.get("modules", {})
    if not modules:
        raise ValueError("Yosys JSON contains no 'modules'")
    if module_name is not None:
        if module_name not in modules:
            raise ValueError(f"Module {module_name!r} not found in Yosys JSON")
        return module_name, modules[module_name]
    for name, mod in modules.items():
        attrs = mod.get("attributes", {})
        top_attr = attrs.get("top")
        if top_attr in (1, "1", "00000000000000000000000000000001"):
            return name, mod
    # Fallback: first module
    first = next(iter(modules.items()))
    return first[0], first[1]


def _extract_bit_inits(mod: dict[str, Any]) -> dict[int, int]:
    """Extract optional per-wire initial values from Yosys netnames attributes."""
    inits: dict[int, int] = {}
    for net in mod.get("netnames", {}).values():
        attrs = net.get("attributes", {})
        init_val = attrs.get("init")
        if init_val is None:
            continue
        bits = net.get("bits", [])
        if isinstance(init_val, int):
            for i, b in enumerate(bits):
                if isinstance(b, int):
                    inits[b] = (init_val >> i) & 1
        elif isinstance(init_val, str):
            # Yosys bit strings are MSB-first
            rev = init_val[::-1]
            for i, b in enumerate(bits):
                if isinstance(b, int) and i < len(rev):
                    inits[b] = 1 if rev[i] == "1" else 0
    return inits


def _lower_comb_cell(gb: GateBuilder, ctype: str, conns: dict[str, list[Any]], wire_map: dict[int, int]) -> int:
    def get_bit(pin: str) -> int:
        b = conns[pin][0]
        if isinstance(b, str):
            return gb.const1 if b == "1" else gb.const0
        if b not in wire_map:
            raise KeyError(f"Wire {b} not yet resolved")
        return wire_map[b]

    if ctype == "$_NOT_":
        return gb.not_(get_bit("A"))
    if ctype == "$_BUF_":
        return get_bit("A")
    if ctype == "$_NOR_":
        return gb.nor(get_bit("A"), get_bit("B"))
    if ctype == "$_AND_":
        return gb.and_(get_bit("A"), get_bit("B"))
    if ctype == "$_OR_":
        return gb.or_(get_bit("A"), get_bit("B"))
    if ctype == "$_XOR_":
        return gb.xor(get_bit("A"), get_bit("B"))
    if ctype == "$_NAND_":
        return gb.nand(get_bit("A"), get_bit("B"))
    if ctype == "$_XNOR_":
        return gb.xnor(get_bit("A"), get_bit("B"))
    if ctype == "$_ANDNOT_":
        return gb.and_(get_bit("A"), gb.not_(get_bit("B")))
    if ctype == "$_ORNOT_":
        return gb.or_(get_bit("A"), gb.not_(get_bit("B")))
    if ctype == "$_MUX_":
        # Standard Yosys $_MUX_: Y = S ? B : A
        return gb.mux(get_bit("S"), get_bit("B"), get_bit("A"))
    raise ValueError(f"Unsupported Yosys combinational cell type {ctype!r}")


def _eval_comb_cells(
    gb: GateBuilder,
    comb_cells: list[tuple[str, str, dict[str, list[Any]]]],
    base_wire_map: dict[int, int],
) -> dict[int, int]:
    """Topologically evaluate all combinational Yosys cells starting from base_wire_map."""
    wire_map = dict(base_wire_map)
    pending = list(comb_cells)
    while pending:
        next_pending: list[tuple[str, str, dict[str, list[Any]]]] = []
        progressed = False
        for cname, ctype, conns in pending:
            try:
                y_node = _lower_comb_cell(gb, ctype, conns, wire_map)
            except KeyError:
                next_pending.append((cname, ctype, conns))
                continue
            y_wire = conns["Y"][0]
            if isinstance(y_wire, int):
                wire_map[y_wire] = y_node
            progressed = True
        if not progressed and next_pending:
            bad = next_pending[0]
            raise ValueError(f"Combinational cycle or undriven wire in Yosys cell {bad[0]} ({bad[1]})")
        pending = next_pending
    return wire_map


def compile_yosys_json(
    json_obj_or_path: dict[str, Any] | str | Path,
    module_name: str | None = None,
) -> CircuitNetlist:
    """Import a Yosys `write_json` netlist into a pure NOT/NOR CircuitNetlist."""
    if isinstance(json_obj_or_path, (str, Path)):
        text = Path(json_obj_or_path).read_text(encoding="utf-8")
        data = json.loads(text)
    else:
        data = json_obj_or_path

    mod_name, mod = _select_module(data, module_name)
    ports: dict[str, dict[str, Any]] = mod.get("ports", {})
    cells: dict[str, dict[str, Any]] = mod.get("cells", {})
    bit_inits = _extract_bit_inits(mod)

    dff_cells: list[tuple[str, str, dict[str, list[Any]]]] = []
    comb_cells: list[tuple[str, str, dict[str, list[Any]]]] = []
    clk_wires: set[int] = set()

    for cname, cell in cells.items():
        ctype = cell["type"]
        conns = cell["connections"]
        if ctype in _DFF_TYPES:
            dff_cells.append((cname, ctype, conns))
            c_bit = conns.get("C", [None])[0]
            if isinstance(c_bit, int):
                clk_wires.add(c_bit)
        elif ctype in _COMB_TYPES:
            comb_cells.append((cname, ctype, conns))
        else:
            raise ValueError(f"Unsupported Yosys cell type {ctype!r} in cell {cname!r}")

    gb = GateBuilder(name=mod_name)
    base_wire_map: dict[int, int] = {}

    # 1. Allocate inputs (skip clock ports connected to DFF C pins or named 'clk')
    input_wires: set[int] = set()
    for pname, pinfo in ports.items():
        if pinfo.get("direction") != "input":
            continue
        bits = pinfo.get("bits", [])
        if pname == "clk" or (len(bits) == 1 and isinstance(bits[0], int) and bits[0] in clk_wires):
            continue
        in_nodes = gb.add_input(pname, len(bits))
        for b, nid in zip(bits, in_nodes):
            if isinstance(b, int):
                base_wire_map[b] = nid
                input_wires.add(b)

    # 2. Allocate persistent state bits for every DFF Q output
    dff_q_to_state_name: dict[int, str] = {}
    dff_info: list[tuple[str, str, dict[str, list[Any]], int]] = []  # (state_name, ctype, conns, q_wire)
    for idx, (cname, ctype, conns) in enumerate(dff_cells):
        q_wire = conns["Q"][0]
        assert isinstance(q_wire, int)
        # Default init: check netnames init attribute; for $_SDFF_PP1_, default 0 unless attr says 1
        init_v = bit_inits.get(q_wire, 0)
        sname = f"dff_{idx}_{cname}"
        s_nodes = gb.add_state(sname, 1, init_val=init_v)
        base_wire_map[q_wire] = s_nodes[0]
        dff_q_to_state_name[q_wire] = sname
        dff_info.append((sname, ctype, conns, q_wire))

    # 3. Lower pre-clock combinational logic
    pre_wires = _eval_comb_cells(gb, comb_cells, base_wire_map)

    def resolve_bit(b: Any, wmap: dict[int, int]) -> int:
        if isinstance(b, str):
            return gb.const1 if b == "1" else gb.const0
        return wmap[b]

    # 4. Compute next_state for every DFF
    next_state_map: dict[str, list[int]] = {}
    post_base_wires: dict[int, int] = {}
    for w in input_wires:
        post_base_wires[w] = base_wire_map[w]

    for sname, ctype, conns, q_wire in dff_info:
        d_node = resolve_bit(conns["D"][0], pre_wires)
        if ctype == "$_DFF_P_":
            nxt = d_node
        elif ctype == "$_SDFF_PP0_":
            r_node = resolve_bit(conns["R"][0], pre_wires)
            nxt = gb.mux(r_node, gb.const0, d_node)
        elif ctype == "$_SDFF_PP1_":
            r_node = resolve_bit(conns["R"][0], pre_wires)
            nxt = gb.mux(r_node, gb.const1, d_node)
        elif ctype == "$_DFFE_PP_":
            e_node = resolve_bit(conns["E"][0], pre_wires)
            nxt = gb.mux(e_node, d_node, base_wire_map[q_wire])
        else:
            raise ValueError(ctype)
        next_state_map[sname] = [nxt]
        post_base_wires[q_wire] = nxt

    # 5. Evaluate post-clock combinational outputs so outputs reflect post-tick state
    post_wires = _eval_comb_cells(gb, comb_cells, post_base_wires)

    output_signals: dict[str, list[int]] = {}
    for pname, pinfo in ports.items():
        if pinfo.get("direction") != "output":
            continue
        bits = pinfo.get("bits", [])
        output_signals[pname] = [resolve_bit(b, post_wires) for b in bits]

    # 6. Compute Frame 0 initial output values (with inputs=0 and DFF Q = init_v)
    init_gb = GateBuilder(name="_yosys_init")
    init_base: dict[int, int] = {w: init_gb.const0 for w in input_wires}
    for _, _, _, q_wire in dff_info:
        init_base[q_wire] = init_gb.const1 if bit_inits.get(q_wire, 0) else init_gb.const0
    init_wires = _eval_comb_cells(init_gb, comb_cells, init_base)
    init_out_nodes: dict[str, list[int]] = {}
    for pname, pinfo in ports.items():
        if pinfo.get("direction") != "output":
            continue
        bits = pinfo.get("bits", [])
        init_out_nodes[pname] = [
            (init_gb.const1 if b == "1" else init_gb.const0) if isinstance(b, str) else init_wires[b]
            for b in bits
        ]
    init_nl = init_gb.build({}, init_out_nodes, prune=True)
    _, init_output_values = init_nl.eval_tick(init_nl.init_bits, [])

    return gb.build(
        next_state_map=next_state_map,
        output_signals=output_signals,
        init_output_values=init_output_values,
        prune=True,
    )
