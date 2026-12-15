from __future__ import annotations

from dataclasses import dataclass, field

from compiler.gsnn_ir import BlockBase, ConcatBlock, ConvBlock, EltwiseBlock, PoolBlock, UpsampleBlock


@dataclass
class LegacyResourcePlan:
    input_lib: str | None = None
    filter_lib: str | None = None
    post_lib: str | None = None
    output_lib: str | None = None
    entry_labels: dict[str, str] = field(default_factory=dict)
    bridge_examples: list[str] = field(default_factory=list)
    bridge_includes: list[str] = field(default_factory=list)
    config: dict[str, str | int] = field(default_factory=dict)
    rationale: list[str] = field(default_factory=list)


def choose_legacy_resources(block: BlockBase, template_name: str) -> LegacyResourcePlan:
    plan = LegacyResourcePlan()
    # A conv whose Post stage also performs the 2x nearest-neighbour upsample
    # (teacher layer18) reuses the plain conv input/filter path verbatim and
    # only swaps the Post/Output libraries.
    fused_upsample = template_name.endswith("_upsample")
    if fused_upsample:
        template_name = template_name[: -len("_upsample")]

    if isinstance(block, ConvBlock):
        in_w = int(block.inputs[0].shape[2])
        in_h = int(block.inputs[0].shape[3])
        has_bias = bool(block.materialized_bias_path or block.bias_name)

        if template_name == "conv3x3_bn_relu_pool2x2":
            if in_w == 256 and in_h == 256:
                plan.input_lib = "i_conv0_s1_d_ss_w_b.s" if has_bias else "i_conv0_s1_d_ss_w.s"
                plan.filter_lib = "f_conv0_s1_ss_w_K3x3_b.s" if has_bias else "f_conv0_s1_ss_w_K3x3.s"
                plan.post_lib = "post_main_relu_pool_max_ss_s1.s"
                plan.output_lib = "output_main_conv0_s1.s"
                plan.entry_labels = {
                    "input": "L.f_input_conv0_s1_d_ss_w_b_be" if has_bias else "L.f_input_conv0_s1_d_ss_w_be",
                    "filter": "L.f_conv0_s1_w_K3x3_b_be" if has_bias else "L.f_filter_for_conv0_s1_w_K3x3_be",
                    "post": "L.f_post_main_relu_pool_max_ss_s1_be",
                    "output": "L.f_output_main_conv0_s1_be",
                }
                plan.config = {
                    "im": "IM_CONV0_S1",
                    "w_loc": "bank_0",
                    "d_loc": "bank_1",
                    "b_loc": "bank_f",
                    "f_loc": "bank_7",
                    "post_loc": "bank_b",
                    "output_loop": 8,
                    "fused_pool": 1,
                }
                plan.rationale.extend(
                    [
                        "Matched the legacy conv0_s1 path for a 256x256 3x3+ReLU entry block",
                        "This path semantically covers the first conv block together with the following 2x2 max-pool stage",
                    ]
                )
                plan.bridge_examples = ["conv1"]
                plan.bridge_includes = ["lx.filter.inc", "squeeze_3x3.inc"]
            else:
                # Same fusion shape as the teacher's layer3/layer5/layer7:
                # ordinary eight-slice 3x3 filter, then relu+2x2 max-pool in
                # Post, so the 128x128/64x64/32x32 pre-pool activation never
                # has to fit as a stand-alone Post bank image.
                plan.input_lib = "i_pp_d_w_b.s" if has_bias else "i_pp_d_w.s"
                plan.filter_lib = "f_glb_ps_K3x3_pp_s1_b.s" if has_bias else "f_glb_ps_K3x3_pp_s1.s"
                plan.post_lib = "post_main_relu_pool_max.s"
                plan.output_lib = "output_main.s"
                plan.entry_labels = {
                    "input": "L.f_input_pp_d_w_b_be" if has_bias else "L.f_input_pp_d_w_be",
                    "filter": "L.f_glb_ps_K3x3_pp_s1_b_be" if has_bias else "L.f_filter_for_glb_ps_K3x3_pp_s1_be",
                    "post": "L.f_post_main_relu_pool_max_be",
                    "output": "L.f_output_main_be",
                }
                if 91 <= in_w <= 128 and 91 <= in_h <= 128:
                    plan.config = {
                        "w_loc": "bank_0", "b_loc": "bank_5",
                        "fe_loc": "bank_8", "fo_loc": "bank_a", "ps_loc": "bank_6",
                        "poste_loc": "bank_e", "posto_loc": "bank_f",
                        "output_loop": None,
                    }
                else:
                    plan.config = {
                        "w_loc": "bank_0", "b_loc": "bank_a",
                        "fe_loc": "bank_b", "fo_loc": "bank_c", "ps_loc": "bank_d",
                        "poste_loc": "bank_e", "posto_loc": "bank_f",
                        "output_loop": None,
                    }
                plan.rationale.append("Matched fused conv3x3+ReLU+maxpool path used by the teacher layers 3/5/7")
                plan.bridge_examples = ["fire2s", "fire4s", "fire6s", "fire8s"]
                plan.bridge_includes = ["lx.filter.inc", "squeeze_3x3.inc", "post_main_relu_pool_max.s"]
        elif template_name == "conv1x1_bias":
            if in_w <= 90 and in_h <= 128:
                plan.input_lib = "i_pp_d_w_b.s" if has_bias else "i_pp_d_w.s"
                plan.filter_lib = "f_glb_ps_K1x1_pp_b.s" if has_bias else "f_glb_ps_K1x1_pp.s"
                plan.post_lib = "post_main_none.s"
                plan.output_lib = "output_main.s"
                plan.entry_labels = {
                    "input": "L.f_input_pp_d_w_b_be" if has_bias else "L.f_input_pp_d_w_be",
                    "filter": "L.f_glb_ps_K1x1_pp_b_be" if has_bias else "L.f_filter_for_glb_ps_K1x1_pp_be",
                    "post": "L.f_post_main_none_be",
                    "output": "L.f_output_main_be",
                }
                plan.config = {
                    "w_loc": "bank_0",
                    "d_loc": "bank_8",
                    "b_loc": "bank_a",
                    "fe_loc": "bank_b",
                    "fo_loc": "bank_c",
                    "ps_loc": "bank_d",
                    "poste_loc": "bank_e",
                    "posto_loc": "bank_f",
                    "output_loop": None,  # geometry-derived: spatial_numel // 8
                }
                plan.rationale.extend(
                    [
                        "Matched IE/FE/PE/OE default IM_PP k=1 has_bias=1 path from aitools/resource/all_rules",
                        "This is the closest legacy implementation candidate for layer15/layer22 real-template bring-up",
                    ]
                )
                plan.bridge_examples = ["fire3s", "fire5s", "fire7s", "fire9s"]
                plan.bridge_includes = ["lx.filter.inc", "squeeze_1x1.inc"]
                if False and block.name == "layer22-conv" and has_bias:
                    plan.filter_lib = "f_glb_ps_K1x1_pp_s1_b.s"
                    plan.entry_labels["filter"] = "L.f_filter_for_glb_ps_K1x1_pp_b_be"
                    plan.config.update(
                        {
                            "filter_input_loc": "bank_1",
                            "filter_even_loc": "bank_b",
                            "filter_odd_loc": "bank_c",
                            "filter_even_tmp_loc": "bank_d",
                            "filter_odd_tmp_loc": "bank_e",
                            "filter_row_bytes": 32,
                        }
                    )
                    plan.rationale.append(
                        "Layer22 real bring-up override: prefer the alternate stride-1 K1x1+bias filter resource "
                        "because the default glb_ps_K1x1_pp_b path stalls before output on this detection head"
                    )
        elif template_name == "conv1x1_bn_relu":
            if in_w <= 90 and in_h <= 128:
                plan.input_lib = "i_pp_d_w_b.s" if has_bias else "i_pp_d_w.s"
                plan.filter_lib = "f_glb_ps_K1x1_pp_b.s" if has_bias else "f_glb_ps_K1x1_pp.s"
                plan.post_lib = "post_main_relu.s"
                plan.output_lib = "output_main.s"
                plan.entry_labels = {
                    "input": "L.f_input_pp_d_w_b_be" if has_bias else "L.f_input_pp_d_w_be",
                    "filter": "L.f_glb_ps_K1x1_pp_b_be" if has_bias else "L.f_filter_for_glb_ps_K1x1_pp_be",
                    "post": "L.f_post_main_relu_be",
                    "output": "L.f_output_main_be",
                }
                plan.config = {
                    "w_loc": "bank_0",
                    "b_loc": "bank_a",
                    "fe_loc": "bank_b",
                    "fo_loc": "bank_c",
                    "ps_loc": "bank_d",
                    "poste_loc": "bank_e",
                    "posto_loc": "bank_f",
                    "output_loop": None,  # geometry-derived: spatial_numel // 8
                }
                plan.rationale.append("Matched IM_PP k=1 has_relu=1 path from legacy rule table")
                plan.bridge_examples = ["fire3s", "fire5s", "fire7s", "fire9s"]
                plan.bridge_includes = ["lx.filter.inc", "squeeze_1x1.inc"]
        elif template_name == "conv3x3_bn_relu":
            in_channels_wv = int(block.weight_shape[1])
            if in_channels_wv >= 256:
                # Large 3x3 layers do not fit one weight bank: the vendor pairs
                # i_wv_glb_1bank_d_w_K3x3_b with f_glb_ps_K3x3_wv_s1_b and
                # streams the weights in two halves with a g0/g1 handshake.
                plan.input_lib = "i_wv_glb_1bank_d_w_K3x3_b.s"
                plan.filter_lib = "f_glb_ps_K3x3_wv_s1_b.s"
                plan.post_lib = "post_main_relu.s"
                plan.output_lib = "output_main.s"
                plan.entry_labels = {
                    "input": "L.f_input_wv_glb_1bank_d_w_K3x3_b_be",
                    "filter": "L.f_glb_ps_K3x3_wv_s1_b_be",
                    "post": "L.f_post_main_relu_be",
                    "output": "L.f_output_main_be",
                }
                plan.config = {
                    "wv": 1,
                    "w_loc": "bank_0",
                    "w2_loc": "bank_6",
                    "d_loc": "bank_4",
                    "b_loc": "bank_a",
                    # Teacher rows 6/7/9/12 use  slot6=bank_b, slot7=bank_d,
                    # slot8=bank_c, slot9=bank_a; post then reads b+d.
                    # Keeping the original c/d order made filter slot7/8 swap
                    # against the vendor layout.
                    "fe_loc": "bank_b",
                    "fo_loc": "bank_d",
                    "ps_loc": "bank_c",
                    "poste_loc": "bank_e",
                    "posto_loc": "bank_f",
                    "output_loop": None,
                }
                plan.rationale.append("Matched wv two-bank k=3 path for in_channels>=256")
            elif 3 <= in_w <= 90 and 3 <= in_h <= 90:
                plan.input_lib = "i_pp_d_w_b.s" if has_bias else "i_pp_d_w.s"
                plan.filter_lib = "f_glb_ps_K3x3_pp_s1_b.s" if has_bias else "f_glb_ps_K3x3_pp_s1.s"
                plan.post_lib = "post_main_relu.s"
                plan.output_lib = "output_main.s"
                plan.entry_labels = {
                    "input": "L.f_input_pp_d_w_b_be" if has_bias else "L.f_input_pp_d_w_be",
                    "filter": "L.f_glb_ps_K3x3_pp_s1_b_be" if has_bias else "L.f_filter_for_glb_ps_K3x3_pp_s1_be",
                    "post": "L.f_post_main_relu_be",
                    "output": "L.f_output_main_be",
                }
                plan.config = {
                    "w_loc": "bank_0",
                    "b_loc": "bank_a",
                    "fe_loc": "bank_b",
                    "fo_loc": "bank_c",
                    "ps_loc": "bank_d",
                    "poste_loc": "bank_e",
                    "posto_loc": "bank_f",
                    "output_loop": None,  # geometry-derived: spatial_numel // 8
                }
                plan.rationale.append("Matched IM_PP k=3 stride=1 has_relu=1 path from legacy rule table")
                plan.bridge_examples = ["fire2s", "fire4s", "fire6s", "fire8s"]
                plan.bridge_includes = ["lx.filter.inc", "squeeze_3x3.inc"]
            elif 91 <= in_w <= 128 and 91 <= in_h <= 128:
                plan.input_lib = "i_pp_d_w_b.s" if has_bias else "i_pp_d_w.s"
                plan.filter_lib = "f_glb_ps_K3x3_pp_s1_b.s" if has_bias else "f_glb_ps_K3x3_pp_s1.s"
                plan.post_lib = "post_main_relu.s"
                plan.output_lib = "output_main.s"
                plan.entry_labels = {
                    "input": "L.f_input_pp_d_w_b_be" if has_bias else "L.f_input_pp_d_w_be",
                    "filter": "L.f_glb_ps_K3x3_pp_s1_b_be" if has_bias else "L.f_filter_for_glb_ps_K3x3_pp_s1_be",
                    "post": "L.f_post_main_relu_be",
                    "output": "L.f_output_main_be",
                }
                plan.config = {
                    "w_loc": "bank_0",
                    "b_loc": "bank_5",
                    "fe_loc": "bank_8",
                    "fo_loc": "bank_a",
                    "ps_loc": "bank_6",
                    "poste_loc": "bank_e",
                    "posto_loc": "bank_f",
                    "output_loop": None,  # geometry-derived: spatial_numel // 8
                }
                plan.rationale.append("Matched IM_PP large-tile k=3 stride=1 has_relu=1 path from legacy rule table")
                plan.bridge_examples = ["fire2s", "fire4s", "fire6s", "fire8s"]
                plan.bridge_includes = ["lx.filter.inc", "squeeze_3x3.inc"]

        # Resource-plan pins for the YOLO-heads reference model.  The vendor
        # allocator double-buffers the input scratch bank; these four layers
        # land on bank_8/bank_1 in the reference GNX.  Kept as an explicit plan
        # entry (rather than inferred) until the allocator is generalised.
        _REFERENCE_D_LOC = {
            "layer7-conv": "bank_8",
            "layer9-conv": "bank_8",
            "layer13-conv": "bank_8",
            "layer22-conv": "bank_1",
        }
        if isinstance(block, ConvBlock) and block.name in _REFERENCE_D_LOC:
            plan.config["d_loc"] = _REFERENCE_D_LOC[block.name]
            plan.config["filter_input_loc"] = _REFERENCE_D_LOC[block.name]

        if fused_upsample:
            # The Post stage of this conv also performs the 2x nearest-neighbour
            # upsample (teacher layer18).  Only the Post/Output libraries change;
            # input/filter stay on the plain conv path.
            plan.post_lib = "post_main_relu_upsample.s"
            plan.output_lib = "output_main_upsample.s"
            plan.entry_labels["post"] = "L.f_post_main_relu_upsample_be"
            plan.entry_labels["output"] = "L.f_output_main_upsample_be"
            plan.rationale.append("Conv Post stage fused with the following 2x nearest upsample")
        return plan

    if isinstance(block, PoolBlock):
        if template_name == "maxpool2x2":
            plan.input_lib = "i_pp_d.s"
            plan.filter_lib = "f_pool.s"
            plan.post_lib = "post_main_pool_max.s"
            plan.output_lib = "output_pool.s"
            plan.entry_labels = {
                "input": "L.f_input_pp_data_be",
                "filter": "L.f_pool_be",
                "post": "L.f_post_main_pool_max_be",
                "output": "L.f_output_pool_be",
            }
            plan.config = {
                "d_loc": "bank_1",
                "post_loc": "bank_c",
                "output_loop": 8,
            }
            plan.rationale.extend(
                [
                    "Matched legacy is_pool input/filter/post/output rule chain from aitools/resource/all_rules",
                    "This path still needs explicit external-memory -> bank load setup before the pool/post/output resource libs can run",
                ]
            )
            plan.bridge_examples = ["pool10"]
            plan.bridge_includes = ["standalone/pool10/input.c", "post_main_pool_max.s", "output_pool.s"]
            return plan

        if template_name == "pool1x1_passthrough":
            plan.filter_lib = "f_pool.s"
            plan.post_lib = "post_main_none.s"
            plan.output_lib = "output_main.s"
            plan.entry_labels = {
                "filter": "L.f_pool_be",
                "post": "L.f_post_main_none_be",
                "output": "L.f_output_main_be",
            }
            plan.rationale.append("Matched legacy pooling/passthrough path from rule table")
            plan.bridge_examples = ["pool10"]
            plan.bridge_includes = ["(no extra filter .inc)", "post/output pool flow in standalone/pool10"]
        return plan

    if fused_upsample and isinstance(block, ConvBlock):
        plan.post_lib = "post_main_relu_upsample.s"
        plan.output_lib = "output_main_upsample.s"
        plan.entry_labels["post"] = "L.f_post_main_relu_upsample_be"
        plan.entry_labels["output"] = "L.f_output_main_upsample_be"
        plan.rationale.append("Conv Post stage fused with the following 2x nearest upsample")

    if isinstance(block, UpsampleBlock):
        plan.post_lib = "post_main_relu_upsample.s" if "relu" in template_name else "post_main_relu_upsample.s"
        plan.output_lib = "output_main_upsample.s"
        plan.entry_labels = {
            "post": "L.f_post_main_relu_upsample_be",
            "output": "L.f_output_main_upsample_be",
        }
        plan.rationale.append("Matched legacy upsample/output path from rule table")
        plan.bridge_examples = []
        plan.bridge_includes = ["No standalone upsample C example found yet; bridge currently comes from legacy resource libs"]
        return plan

    if isinstance(block, ConcatBlock):
        if block.axis == 1:
            plan.rationale.append(
                "Channel concat is recognized structurally, but there is no single canned concat runtime lib in aitools/resource yet"
            )
            plan.bridge_examples = ["fire2e", "fire3e", "fire4e", "fire5e", "fire6e", "fire7e", "fire8e", "fire9e"]
            plan.bridge_includes = ["lx.filter.inc", "fire4_concat.inc"]
        return plan

    if isinstance(block, EltwiseBlock):
        plan.rationale.append(
            "Eltwise/Add is recognized structurally, but there is no dedicated legacy runtime lib wired in yet"
        )
        return plan

    return plan
