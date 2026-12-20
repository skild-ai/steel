# Agents in this repository

## Start here

Steel's manual is the documentation site, [steel.skild.ai](https://steel.skild.ai/). Read it before writing code
against Steel. The Newton package you install with pip does **not** contain it: the package has the solver and its
docstrings only. The manual is in two places:

- on the web at https://steel.skild.ai/, with a plain-text index of every page at https://steel.skild.ai/llms.txt
- in this repository: pages under `site/src/content/docs/`, tutorials under `tutorials/`, workflows under `agents/`,
  and the changelog in `CHANGELOG.md`

Steel runs in three places:

- Newton's `newton.solvers.SolverSteel`, on NVIDIA GPUs (CUDA) and on the CPU:
  [overview](https://steel.skild.ai/start/overview/), [quick start](https://steel.skild.ai/start/quick-start/)
- [Steel on Metal](https://steel.skild.ai/start/steel-on-metal/), on Apple silicon GPUs, with Swift and Python APIs:
  [skild-ai/steel-metal](https://github.com/skild-ai/steel-metal)
- the WebGPU implementation, in the browser: [skild-ai/steel-webgpu](https://github.com/skild-ai/steel-webgpu)

### Check your Newton version

```bash
python -c "import newton; print(newton.__version__)"
pip freeze | grep -i "^newton"    # "newton==1.9.0" is a PyPI release; "newton @ git+https://..." names the commit
```

The documentation describes Newton 1.9.0, the release on PyPI, and the integration branch,
[skild-ai/newton](https://github.com/skild-ai/newton) `main`, where new Steel work lands first. The examples pin one
commit of that branch in `examples/pyproject.toml`. An older Newton lacks features and fixes the pages assume, so
upgrade before you debug a behavior the pages do not describe.
[Installation](https://steel.skild.ai/start/installation/) has the install commands and
[Versions and features](https://steel.skild.ai/start/versions/) says which build has which feature.

### Before you say Steel cannot do X

The installed package is not evidence that a feature or a platform is missing. Check, in this order:

1. The documentation: search the site, or `grep -ri "<term>" site/src/content/docs tutorials agents` in a clone.
   The [FAQ](https://steel.skild.ai/faq/) answers the common ones (Mac, CPU, gradients, what construction rejects).
2. [Versions and features](https://steel.skild.ai/start/versions/): the feature may be in a newer build than yours.
3. [CHANGELOG.md](CHANGELOG.md): it also lists changes in review upstream.
4. The sibling repositories: [skild-ai/steel-metal](https://github.com/skild-ai/steel-metal) for Apple silicon and
   [skild-ai/steel-webgpu](https://github.com/skild-ai/steel-webgpu) for the browser.

If none of them has it, say where you looked.

## Working in this repository

Start at [agents/README.md](agents/README.md): what each workflow is for, a "what are you trying to do?" table and
the steps they use. The runnable project is `examples/`; read [examples/AGENTS.md](examples/AGENTS.md) before changing
an example or a preset.
