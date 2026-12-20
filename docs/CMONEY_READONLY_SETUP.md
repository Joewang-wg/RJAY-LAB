# CMoney read-only cloud test

This is the first connectivity test for the CMoney **virtual** stock account.
It is deliberately read-only: it can log in and query account info, inventory,
and outstanding orders. It contains no buy, sell, cancel, or rebalance code.

## Before running

The repository is currently public. The workflow therefore prints only
non-sensitive pass/fail metadata and row counts. It does not print balances,
stock codes, order details, account IDs, credentials, or cookies. Do not add
credentials to source files, workflow YAML, commits, or chat messages.

In GitHub, open **Settings → Secrets and variables → Actions → New repository
secret** and add:

- `CMONEY_ACCOUNT`: the email/account used to log in to CMoney virtual trading.
- `CMONEY_PASSWORD`: that account's password.
- `CMONEY_AID` (optional): a specific virtual sub-account ID. Leave unset to
  use the first virtual account returned by CMoney.

Then open **Actions → CMoney Read-only Account Check → Run workflow**.

## Expected success output

- `CMONEY_READONLY_CHECK=OK`
- `ACCOUNT_INFO_READ=OK`
- `NO_ORDERS_SUBMITTED=YES`

Only account/position/order row counts are printed. No account data artifact
is uploaded because this repository is public.

## Important limitations

- The CMoney endpoints are undocumented and the Python wrapper from which
  their names were derived is community-maintained, not an official API.
- CMoney may change its login page or endpoints. A failed check does not prove
  the credentials are wrong.
- This workflow is manual only. No recurring schedule and no trading actions
  are enabled.
- Do not add any order-submission code until read-only access is confirmed
  and the account's virtual-trading status is independently verified.
