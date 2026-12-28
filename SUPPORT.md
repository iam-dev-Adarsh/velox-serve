# Support

Thanks for using Velox Serve. This guide explains where to get help and what to include so that deployment and performance problems can be reproduced.

## Before opening an issue

- Read the README and the documentation in the `docs` folder.
- Check the existing issues to see whether your question has already been answered.
- Try the latest release or the latest `main` branch, as the problem may already be fixed.

## Reporting a problem

Open an issue and include:

- The Velox Serve version or commit, and how you installed it.
- Your operating system, Rust version if building from source, and GPU model and driver if relevant.
- The model you served and the relevant configuration, with tokens and secrets removed.
- The exact command you ran and the full error message.
- For performance reports, the request shape, concurrency and hardware used for the measurement.

Please do not share API keys, private model weights or private prompts in an issue.

## Asking a question

For usage or deployment questions, open an issue and describe what you are trying to serve, what you expected, and what happened instead.

## Security reports

Please do not report security vulnerabilities in public issues. Follow the process in `SECURITY.md` instead.

## Contributing

Fixes and documentation improvements are welcome. See `CONTRIBUTING.md` and `CODE_OF_CONDUCT.md` before opening a pull request.
