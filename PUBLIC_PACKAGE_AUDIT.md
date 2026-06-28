# Public package audit

- Public root: `<public_repo>`
- Files in package: `83`
- Copied requested artifacts: `75/75`
- Token/secret hits: `0`
- Forbidden/large binary hits: `0`
- Absolute path hits: `0`
- Public-safe status: `PASS`

## Missing optional inputs

- None.

## Token/secret scan

- PASS: no hits.

## Forbidden/large-file scan

- PASS: no hits.

## Absolute path scan

- PASS: no hits.

## Manual git commands

```powershell
cd <public_repo>
git init
git branch -M main
git remote add origin https://github.com/1146G/podcast-ecog-speech-benchmark.git
git add .
git commit -m "Initial public analysis package"
git push -u origin main
```
