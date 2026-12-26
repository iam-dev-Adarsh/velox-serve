# Security Policy

## Supported versions

velox-serve is pre-1.0. Security fixes go to the `main` branch only. There are
no backports to older commits.

## How to report a vulnerability

Report vulnerabilities privately. Do not open a public issue, pull request, or
discussion with the details.

Use one of these two channels:

1. Open a private report with GitHub private vulnerability reporting: go to the
   repository Security tab and click "Report a vulnerability".
2. Email iamvoid03@gmail.com.

Include what you can:

- The affected commit or version.
- The component: `velox-server`, `velox-engine`, the UI, or a deployment file.
- Steps to reproduce, or a small proof of concept.
- The impact you expect.
- Any suggested fix.

## What to expect

This is a small project maintained in personal time. Reports are read as soon as
possible, but there is no guaranteed response time. You will get an answer when
the report is reviewed.

Please give the project time to release a fix before you publish details.

## Scope

In scope: the Rust server and engine crates, the Next.js dashboard, and the
Docker and Modal deployment files in this repository.

Out of scope: third-party dependencies (report those upstream), and issues in
your own model files or API keys.

For the current security model and known gaps, see
[docs/SECURITY.md](docs/SECURITY.md).
