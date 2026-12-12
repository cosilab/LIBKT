# Build and publish the documentation

The site uses [Sphinx](https://www.sphinx-doc.org/),
[MyST Markdown](https://myst-parser.readthedocs.io/), and the
[PyData Sphinx theme](https://pydata-sphinx-theme.readthedocs.io/). The theme
provides navigation, search, light/dark modes, and responsive layouts.

## Local build

From the repository root, create a dedicated environment and install the
`docs` dependency group. Use a recent pip with dependency-group support:

```bash
python -m venv .venv-docs
source .venv-docs/bin/activate
python -m pip install --upgrade pip
python -m pip install --group docs
python -m sphinx -W --keep-going -b html docs docs/_build/html
```

Sphinx treats warnings as errors, including broken documentation references.
The config and schema API pages are generated from source without loading
the model dependencies. The built site is in `docs/_build/html/`, including
the `.nojekyll` file needed to serve Sphinx assets on GitHub Pages.

Preview it over HTTP:

```bash
python -m http.server 8000 --directory docs/_build/html
```

Open <http://localhost:8000>. Rebuild after editing a page.

## Structure and authoring

| Path | Contents |
| --- | --- |
| `docs/index.md` | Landing page and primary navigation |
| `docs/getting-started.md` | Installation and first experiment |
| `docs/user-guide/` | Configuration, data, backends, and analysis guides |
| `docs/experiments.md` | Training and evaluation workflows |
| `docs/reference/` | Generated API and command references |
| `docs/development/` | Contributor and publishing instructions |
| `docs/conf.py` | Sphinx, theme, and version settings |
| `docs/_static/` | Local styles and site icon |

Write pages in Markdown. Register new pages in the nearest `toctree` so
they appear in navigation. Use relative Markdown links to other `.md`
sources; Sphinx converts them to HTML links. Keep runnable examples aligned
with the supplied configs and current CLI.

Wrap autodoc directives in a MyST `eval-rst` fence so Sphinx renders their
generated signatures, member links, and index entries.

## Enable GitHub Pages

After pushing this repository to GitHub, open **Settings → Pages** and
choose **GitHub Actions** as the build and deployment source. This is a
one-time repository setting. No `gh-pages` branch or deployment token is
needed. See GitHub's
[custom workflow guide](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages)
for repository requirements and environment settings.

The `Documentation` workflow in `.github/workflows/docs.yml` then:

1. Builds the site with warnings treated as errors on pull requests.
2. Builds and uploads the site on every push to `main`.
3. Deploys the artifact to the `github-pages` environment after a successful build.

You can also select **Actions → Documentation → Run workflow** on `main`.
Pull requests, including fork pull requests, only build the docs. Deployment
permissions are scoped to the separate deploy job and use GitHub's built-in
token and OpenID Connect support.

## Site address and custom domains

The deployment job reports the live URL in its environment link. A project
site normally lives at `https://OWNER.github.io/REPOSITORY/`. All page and
asset links are relative, so the site also works at a repository subpath.

For a custom domain, configure it in **Settings → Pages**. Optionally set the
Actions repository variable `DOCS_SITE_URL` to the complete public URL,
including the repository path and trailing slash when applicable. The build
uses it for canonical URLs. In GitHub Actions, the theme's repository link
is derived from the workflow environment.
