# Legacy: minimal v3 contract

`Contracts.sol` and `onchain_v3.js` are the minimal contract and replay driver used for the earlier run in
`results/v3` (positions held only a liquidation price; no collateral, debt or health factor). They are
superseded by `contracts/LendingV4.sol` and `onchain.js` and kept only so that the v3 results can be traced.

    node legacy/v3/onchain_v3.js <input.json> <output.json>     # run from the repository root
