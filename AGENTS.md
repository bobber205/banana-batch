# Agent notes

## GitHub account: ALWAYS bobber205
- This repo belongs to `bobber205`. ALWAYS use the bobber205 GitHub login, never any other account.
- Every `gh` call runs as bobber205: `GH_CONFIG_DIR=~/.config/gh-bobber205 gh ...`. If `gh auth status` shows another active account, switch with `gh auth switch -u bobber205` before doing anything on GitHub.
- Commits and pushes go out as bobber205 (`~/.gitconfig` `includeIf` for `~/personal/wait-projects/`). Don't change the repo's git identity or credential helper.
