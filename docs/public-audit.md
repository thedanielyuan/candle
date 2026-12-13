# Public repository review · 13 December 2026

**One personal address is public.** Engine commit `a4f06e0` uses the owner's Gmail address for both author and committer. Preserving the commit IDs carries it into the destination. The other identities are GitHub no-reply addresses. New review commits use a no-reply identity. No history was rewritten. A mailmap cannot remove the address from the original object. If that exposure is unacceptable, stop before cutover and agree a separate history migration. Archiving leaves the original history visible.

| Read-only public refs at inspection | Commits | Observations |
|---|---:|---|
| Engine `main` at `a4f06e0` | 10 | Code, tests, docs, workflow and lockfile. Historical workflow references a secret by name only. No private key material identified. |
| Engine `state` at `eacc4a6` | 8 | Seed plus seven appends. Nine Parquet tables and nine metadata files. The 17 forecast, 7 shadow and 44 intelligence records include public market measurements, model weights, time and operational cadence. |
| Dashboard `main` at `309a713` | 8 | Eight versions of `index.html` with market data, news titles and publisher links. Preserve this separate history under a backup branch. |

Gitleaks 8.30.1 with redaction scanned both bare clones across all refs. No credentials were reported. A second pass checked the 230 engine and eight site blobs for addresses, private paths, embedded URL credentials and key patterns, plus author and committer fields and messages. Matches in the source were validator expressions, a file-URL comment and test fixtures including an example spoof URL. All Parquet fields are doubles or UTC timestamps. The three JSONL histories grew by exact byte prefixes. Their records passed the public-state field and value checks. No wallet addresses, transaction identifiers, personal holdings, local paths or contact details were identified in those logs. The latest hosted ledger origin observed was 05:00 UTC on 13 December. This check read Git data only.

**Limits.** Scanning cannot prove absence. Deleted or unreachable objects, account secrets, runner logs, caches, repository settings and provider redistribution rights are outside the scan. Recheck changed refs before transfer. Treat caches as public. Keep the numerical logs separate from downloads, credentials and raw provider messages. Only a validated `index.html` enters the Pages artifact. The state branch itself remains publicly readable.

The existing seed includes third-party data. Credit [Coin Metrics Community](https://kb.talostrading.com/coinmetrics/packages/coin-metrics-community-data) for on-chain metrics converted to Parquet ([CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)) and [Alternative.me](https://alternative.me/crypto/fear-and-greed-index/) for Fear & Greed. Check the other providers' terms for public redistribution of the existing seed before copying it. Free access alone does not establish redistribution rights.

To repeat from fresh bare clones, run `gitleaks git --redact --log-opts=--all PATH_TO_BARE_CLONE` for each, inspect `git log --all --format=fuller` locally, review all historical file names with `git rev-list --objects --all` and inspect state schemas and appended log values. Never paste raw scanner matches or contact details into Actions logs.
