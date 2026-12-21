# Dates of the kept ontologies

`ontology_dates.csv` gives, for each kept file of the releases it was run on,
when the ontology first appeared and the date of the version the release holds,
with what each date is based on. It is written by `pipeline/date_ontologies.py`
and is **not yet part of a release**; the site's Timeline page says so.

## Method

* **GitHub** (`github_first_commit`, `github_last_change`): the file's history
  in the GitHub API (`GET /repos/{repository}/commits` with `path` and `sha`),
  read from the commit the release pinned. The first date is the author date of
  the oldest commit under the file's current path; a file renamed inside its
  repository is flagged (`first_commit_renamed`), not followed, and forks are
  flagged (`is_fork`), not corrected. The version date is the author date of the
  newest commit that changed the file as of the pinned commit (the pinned commit is
  mostly the repository's last commit before the harvest); when that commit is gone,
  the newest commit on the default branch (`github_default_branch`); when the path is
  not at that commit, the pinned commit itself (`github_pinned_commit`).
* **Paper & Repository** (`paper_year`, `file_date`, `url_date`, `file_version_date`):
  the first date is the year of the ontology's paper, else the earliest date written
  in the file; the version date is a date in the source URL, else the latest date
  written in the file. Both come from `scholar/input/pr_years.csv`, and only rows the
  maintainers accepted there (`checked` = yes) count. Files served from GitHub also
  get the GitHub method.
* **DOS-DP** (`obo_release`): the release date in the source URL. Their creation
  years were not collected, so they have no first date.

A first date from GitHub says when the file first appeared under its current path,
not when a pattern was added to it.

The GitHub API's answers name commit authors; the table, this README and the
collector's cache keep only dates, SHAs and statuses.

## This run

* Collected: 2026-12-21, for release v2.1.0.
* Requests to the GitHub API in this run: 0. Answers already in the
  collector's cache (outside the repository) are not requested again.
* Rows of this run: 684.

Rows by status (`row_status`):

| Dataset | Value | Rows |
|---|---|---:|
| OBO | `not_github` | 8 |
| github | `ok` | 633 |
| github | `repo_unavailable` | 7 |
| noOBO | `no_repository` | 33 |
| noOBO | `ok` | 3 |

Rows by the basis of their first date (`first_basis`):

| Dataset | Value | Rows |
|---|---|---:|
| OBO | `none` | 8 |
| github | `github_first_commit` | 633 |
| github | `none` | 7 |
| noOBO | `file_date` | 1 |
| noOBO | `github_first_commit` | 1 |
| noOBO | `none` | 1 |
| noOBO | `paper_year` | 33 |
