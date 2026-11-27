# TLlama Inkling Vulkan defaults

The TLlama build uses the `all-v3` profile when the Vulkan backend can match
the required graph and device capabilities. The Inkling decode views and
short-convolution scheduling changes default to on for layers mapped to Vulkan.
Set overrides in the server process environment before startup.

| Variable | Default | Turn off |
| --- | --- | --- |
| `GGML_VK_ENABLE_RESIDUAL_GATE_FUSION` | `1` | `0` |
| `GGML_VK_ENABLE_L2_CLIP_FUSION` | `1` | `0` |
| `GGML_VK_ENABLE_SHORT_CONV_FUSION` | `1` | `0` |
| `GGML_VK_ENABLE_SITU_FUSION` | `1` | `0` |
| `GGML_VK_ENABLE_ROUTER_EPS_FUSION` | `1` | `0` |
| `GGML_VK_ENABLE_REL_BIAS_FUSION` | `1` | `0` |
| `GGML_VK_ENABLE_CONTROLLER_FUSION` | `1` | `0` |
| `GGML_VK_ENABLE_NVFP4_ID_PACKED` | `1` | `0` |
| `GGML_VK_SHORT_CONV_HISTORY` | `fused` | `off` |
| `GGML_VK_ENABLE_INDEXED_BIAS` | `1` | `0` |
| `GGML_VK_INKLING_DEPTH_MIX` | `v3` | `off` |
| `GGML_VK_ENABLE_INKLING_CONTROLLER_DOWN` | `1` | `0` |
| `LLAMA_INKLING2_DECODE_VIEWS` | `1` on Vulkan layers | `0` |

For the pre-`all-v3` profile, override only the last four variables. To disable
all of the TLlama optimizations listed here, apply the entire right column.
Set both short-convolution overrides to also turn off its graph scheduling
changes. With indexed bias disabled, relative-bias fusion can still match the
fallback graph.

`GGML_VK_CONTROLLER_LANES` defaults to `32` and still accepts `8` and `16`.
The short-convolution modes `ordered` and `split` and depth-mix mode `single`
remain available for comparison.
