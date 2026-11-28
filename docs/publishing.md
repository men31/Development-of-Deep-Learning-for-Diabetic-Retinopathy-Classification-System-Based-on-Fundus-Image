# Publishing a new repository

Copy the **contents** of `github_ready` into a new directory outside the old repository.
The new directory should have `pyproject.toml`, `README.md`, and `src/` at its root.
Do not initialize a nested Git repository in the old working tree.

Before publication, choose the repository name, add accurate authorship information,
and select a license. No license or attribution has been invented for this export.
Check that all code and data you intend to distribute can be published under those terms.

From the new directory:

```bash
git init
git add .
git commit -m "Organize retinal image grading research package"
git branch -M main
git remote add origin YOUR_NEW_REPOSITORY_URL
git push -u origin main
```

## Documentation hosting

The included CI workflow builds documentation but does not publish it automatically.
To publish, enable GitHub Pages from the `gh-pages` branch and run locally:

```bash
mkdocs gh-deploy
```

Add the actual `repo_url` and `site_url` to `mkdocs.yml` after creating the repository.
See the [MkDocs configuration reference](https://www.mkdocs.org/user-guide/configuration/).

## Release checklist

- Run tests, build the wheel, and build documentation with strict validation.
- Confirm generated data, weights, and logs are ignored.
- Replace synthetic examples with verified results only when their provenance is documented.
- Add the project description, topics, documentation URL, and a tagged release on GitHub.
