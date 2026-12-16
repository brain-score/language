> **Unified Model Interface:** this branch is installed together with `core`, `vision` and `unified` from their
> checkouts; see [the install page of unified](https://github.com/KartikP/brainscore-unified/blob/unified-model-interface-v2/docs/guides/install.md).

[![Build Status](https://app.travis-ci.com/brain-score/language.svg?token=vqt7d2yhhpLGwHsiTZvT&branch=main)](https://app.travis-ci.com/brain-score/language)
[![Documentation Status](https://readthedocs.org/projects/brain-score-language/badge/?version=latest)](https://brain-score-language.readthedocs.io/en/latest/?badge=latest)
[![Website Status](https://img.shields.io/website.svg?down_color=red&down_message=offline&up_message=online&url=http%3A%2F%2Fwww.brain-score.org/language)](http://www.brain-score.org/language/)
[![Contributor Covenant](https://img.shields.io/badge/Contributor%20Covenant-2.1-4baaaa.svg)](code_of_conduct.md) 

Brain-Score Language is a platform to evaluate computational models of language on their match to behavioral and neural
measurements in the domain of language processing. The intent of Brain-Score is to adopt many (ideally all) the
experimental benchmarks in the field for the purpose of model testing, falsification, and comparison. To that end,
Brain-Score operationalizes experimental data into quantitative benchmarks that any model candidate following
the `ArtificialSubject` interface can be scored on.

> **UMI integration:** Existing domain plugins remain supported. Use
> `brainscore.BrainScoreModel` for extraction and task helpers, or implement
> `Subject.participate(session)` for a custom session integration. A native
> `Subject` does not require `process()`. See
> [docs/UMI_MIGRATION.md](docs/UMI_MIGRATION.md).

See the [Documentation](https://brain-score-language.readthedocs.io) for more details.

Brain-Score is made by and for the community. To contribute,
please [send in a pull request](https://github.com/brain-score/language/pulls).

## Alpha status
This repository is under active development, and should be considered to be in an alpha status.
Code is likely to change substantially, without backwards compatibility.
Please let us know of any problems by [creating an issue](https://github.com/brain-score/language/issues/new).

## Setup

This installs this checkout with the core that it pins:

```bash
python -m pip install -r requirements-v2.txt -e "." # change "." to ".[test]" to include testing dependencies
```

Please note that plugins (models, benchmarks, data, and metrics) may require additional dependencies beyond those installed here. Default behavior will install these dependencies directly into the runtime environment. 

To avoid conflicts, we encourage either using an environment manager or setting the `BS_INSTALL_DEPENDENCIES` environment variable to either `no` or `newenv` (e.g. `export BS_INSTALL_DEPENDENCIES=newenv`). 

`no` will leave all dependency installation up to the user, whereas `newenv` will create a new `conda` environment for the duration of the run. If you would like to use the `newenv` option and do not already have `conda` installed, you can follow the installation instructions [here](https://docs.conda.io/projects/conda/en/latest/user-guide/install/index.html).

## Usage

Score an existing model on an existing benchmark:

```bash
python brainscore_language score --model_identifier='distilgpt2' --benchmark_identifier='Futrell2018-pearsonr'
```

## License

MIT license
