#!/bin/bash
set -eu
cd "$(dirname "$0")"
rev=a0d02bbb7db24f8a5fbde17e1109d93e66c2e85e
if [[ ! -d upstream ]]; then
    git clone https://github.com/speridlabs/iris-360.git upstream
    git -C upstream checkout --detach "$rev"
fi
test "$(git -C upstream rev-parse HEAD)" = "$rev"
test -d .venv || uv venv -p 3.12
uv pip install --python .venv/bin/python --index https://download.pytorch.org/whl/cpu 'torch==2.13.0+cpu'
uv pip install --python .venv/bin/python ./upstream 'pytest>=9,<10'
