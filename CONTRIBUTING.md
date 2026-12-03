# Contributing guidelines

We welcome any kind of contribution to our software, from simple comment or question to a full fledged [pull request](https://help.github.com/articles/about-pull-requests/). Please read and follow our [Code of Conduct](CODE_OF_CONDUCT.md).

A contribution can be one of the following cases:

1. you have a question;
1. you think you may have found a bug (including unexpected behaviour);
1. you want to make some kind of change to the code base (e.g. to fix a bug, to add a new feature, to update documentation);
1. you want to make a new release of the code base.

The sections below outline the steps in each case.

## You have a question

1. use the search functionality [here](https://github.com/szkuds/tud_lbm/issues) to see if someone already filed the same issue;
2. if your issue search did not yield any relevant results, make a new issue;
3. apply the "Question" label; apply other labels when relevant.

## You think you may have found a bug

1. use the search functionality [here](https://github.com/szkuds/tud_lbm/issues) to see if someone already filed the same issue;
1. if your issue search did not yield any relevant results, make a new issue, making sure to provide enough information to the rest of the community to understand the cause and context of the problem. Depending on the issue, you may want to include:
    - the [SHA hashcode](https://help.github.com/articles/autolinked-references-and-urls/#commit-shas) of the commit that is causing your problem;
    - some identifying information (name and version number) for dependencies you're using;
    - information about the operating system;
1. apply relevant labels to the newly created issue.

## You want to make some kind of change to the code base

1. (**important**) announce your plan to the rest of the community *before you start working*. This announcement should be in the form of a (new) issue;
1. (**important**) wait until some kind of consensus is reached about your idea being a good idea;
1. if needed, fork the repository to your own Github profile and create your own feature branch off of the latest main commit. While working on your feature branch, make sure to stay up to date with the main branch by pulling in changes, possibly from the 'upstream' repository (follow the instructions [here](https://help.github.com/articles/configuring-a-remote-for-a-fork/) and [here](https://help.github.com/articles/syncing-a-fork/));
1. install dependencies (see the [development documentation](docs/notes/README.dev.md#development-install));
1. make sure the existing tests still work by running ``pytest``;
1. **add tests for your change** (see [Testing policy](#testing-policy) below);
1. update or expand the documentation;
1. run the full local quality gate before pushing (see [Quality gate](#quality-gate) below);
1. [push](http://rogerdudler.github.io/git-guide/) your feature branch to (your fork of) the tud_lbm repository on GitHub;
1. create the pull request, e.g. following the instructions [here](https://help.github.com/articles/creating-a-pull-request/).

In case you feel like you've made a valuable contribution, but you don't know how to write or run tests for it, or how to generate the documentation: don't let this discourage you from making the pull request; we can help you! Just go ahead and submit the pull request, but keep in mind that you might be asked to append additional commits to your pull request.

### Testing policy

New functionality must come with tests.

- A change that adds a new operator, CLI command, configuration field, or analysis routine is
  expected to add tests covering it. Operators should also satisfy the protocol conformance tests.
- A bug fix is expected to add a regression test that fails before the fix and passes after it.
- New code must not decrease overall project coverage. This is enforced by the SonarCloud quality
  gate, which runs on every pull request.

Tests live in `tests/` and are run with `pytest`. Mark slow, full-pipeline tests with
`@pytest.mark.slow` so they stay out of the fast CI path; the available markers are listed under
`[tool.pytest.ini_options]` in `pyproject.toml`.

Tests should validate public behaviour and invariants, not internal structure — a refactor that
preserves behaviour should not require rewriting the test suite.

### Quality gate

Run these locally before pushing; CI runs the same checks and will fail the pull request otherwise:

```console
uv run ruff format
uv run ruff check
uv run ty check
uv run pytest --cov --cov-report xml
```

Type checking uses [ty](https://github.com/astral-sh/ty). Suppress a finding with
`# ty: ignore[rule-code]` — not `# type: ignore` — and only as a last resort.

`ruff` and `ty` also run as [pre-commit](https://pre-commit.com/) hooks; install them once with
`uv run pre-commit install`.

#### Sonar MCP prerequisites

The fifth step of the gate is a SonarCloud scan through the `sonarqube-mcp` server, which an
MCP-capable assistant (Claude Code) starts as a Docker container. It needs:

- **Docker installed** (on macOS, Colima). `scripts/sonar_mcp.sh` starts the server and runs
  `colima start` first when the daemon is down, so a stopped daemon no longer shows up as
  `CONNECTION_CLOSED`. To avoid the start-up delay, run Colima at login:
  `brew services start colima`.
- **The image pulled once**, so the first start does not exceed the MCP startup timeout:
  `docker pull mcp/sonarqube`.
- **`SONARQUBE_TOKEN` available to Claude Code** — a SonarCloud user token of a member of the
  `szkuds` organisation. Export it in the launching shell, or set it in the `env` block of the
  gitignored `.claude/settings.local.json`. Never commit it. Check it with
  `curl -s -u "$SONARQUBE_TOKEN:" https://sonarcloud.io/api/authentication/validate`, which must
  answer `{"valid":true}`.
- **`MCP_TIMEOUT` of at least `120000`** (ms) in the same `env` block, so a cold `colima start`
  fits inside the MCP startup timeout.
- Optionally `SONARQUBE_ORG` (defaults to `szkuds`). Do not set `SONARQUBE_URL`; the project is on
  sonarcloud.io.

`.mcp.json` is gitignored, so create it in the repository root:

```json
{
  "mcpServers": {
    "sonarqube-mcp": {
      "type": "stdio",
      "command": "bash",
      "args": ["scripts/sonar_mcp.sh"],
      "env": {
        "SONARQUBE_TOKEN": "${SONARQUBE_TOKEN}",
        "SONARQUBE_ORG": "${SONARQUBE_ORG:-szkuds}"
      }
    }
  }
}
```

`claude mcp list` must then show `sonarqube-mcp` as connected. The server connects with any token,
valid or not: a tool call that answers `Not authorized` means the token is expired or revoked, so
generate a new one under *My Account → Security* on sonarcloud.io.

## Reporting a security vulnerability

Do **not** open a public issue for a security vulnerability. Follow the private reporting process
in [SECURITY.md](SECURITY.md) instead.

## You want to make a new release of the code base

To create a release you need write permission on the repository.

1. Check the author list in [`CITATION.cff`](CITATION.cff)
1. Bump the version using `bump-my-version bump <major|minor|patch>`. For example, `bump-my-version bump major` will increase major version numbers everywhere it's needed (code, meta, etc.) in the repo. **Use the tool rather than editing by hand** — the version string appears in `src/__init__.py`, `pyproject.toml`, `CITATION.cff` and `docs/conf.py`, and editing only one of them leaves the others stale and breaks the next bump.
1. Move the `[Unreleased]` entries in [`CHANGELOG.md`](CHANGELOG.md) under the new version heading, and record any fixed vulnerabilities there explicitly (including CVE identifiers where one was assigned).

1. Go to the [GitHub release page](https://github.com/szkuds/tud_lbm/releases)
1. Press draft a new release button
1. Fill version, title and description field
1. Press the Publish Release button
<!--
For projects that automatically publish to PyPI using a release or publish workflow, something like the following could be useful to add (make sure to replace the names and links):

1. Wait until [PyPi publish workflow](https://github.com/szkuds/tud_lbm/actions/workflows/publish.yml) has completed
1. Verify new release is on [PyPi](https://pypi.org/project/matchms/#history)
-->
<!--
For projects that also build conda packages, e.g. on conda-forge or Bioconda, something like the following could be useful to add (example_for_test taken from matchms, make sure to replace the names and links):

1. Wait until new release is also on Bioconda (https://anaconda.org/bioconda/tud_lbm) via a automaticly created PR on [bioconda recipes repo](https://github.com/bioconda/bioconda-recipes/pulls?q=is%3Apr+is%3Aopen+tud_lbm)
1. Test src from bioconda by manually running [Conda verify](https://github.com/szkuds/tud_lbm/actions/workflows/conda_verify.yml) workflow
-->

Also a Zenodo entry will be made for the release with its own DOI.
