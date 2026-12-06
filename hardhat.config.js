// Local in-process Hardhat network only. Contracts are compiled offline with solc-js (see onchain.js).
module.exports = {
  solidity: "0.8.24",
  networks: { hardhat: { blockGasLimit: 30000000 } },
};
