# License scope

The [MIT license](LICENSE) covers JLuethe’s independent contributions in
`generate.py`, `setup.sh`, `check.sh`, `test_generate.py`, repository
configuration and documentation.

The [Iris-360 SDK](https://github.com/speridlabs/iris-360/tree/a0d02bbb7db24f8a5fbde17e1109d93e66c2e85e),
its test fixtures, model weights and any upstream derivatives are excluded
from this grant. See the [Sperid Iris-360 terms](licenses/Iris-360.md)
and [Black Forest Labs FLUX terms](licenses/FLUX.md), including the
attribution notice in the Iris-360 agreement.

Setup downloads the SDK and dependencies separately. Full generation also
requires model weights. Review the upstream noncommercial terms before
running the model. The MIT grant does not authorize commercial deployment
or hosting of these components.


## X2 runtime

MIT also covers the independent integration code in `x2/`. Upstream code, changes to it, native libraries, model weights and generated outputs are outside that grant. The X2 path depends on [GGML from llama.cpp-omni](https://github.com/tc-mb/llama.cpp-omni/tree/0f7114f0cbe46ae487f6befe2ccd38afaff20ff2), the external Qualcomm SDK, FastRPC and Vulkan drivers. Their respective licenses apply. No SDK, native plugin or model weights are bundled. The courtyard image is an AI-generated example.
