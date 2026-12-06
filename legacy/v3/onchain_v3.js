// Legacy: replay driver for the minimal v3 contract (legacy/v3/Contracts.sol), kept so the v3 results in
// results/v3 can be traced. Superseded by onchain.js and contracts/LendingV4.sol. Run from the repository root.
// Usage: node onchain.js <input.json> <output.json>
// input:  { scenarios: [ { name, pub: [int cents...], liq: [int cents...] }, ... ] }
// output: { scenarios: [ { name, success: [0/1...], gas: [int...] }, ... ], meta: {...} }
const fs = require("fs");
const path = require("path");
const solc = require("solc");
const { ethers } = require("ethers");
const hre = require("hardhat");

function compile() {
  const content = fs.readFileSync(path.join(__dirname, "Contracts.sol"), "utf8");
  const input = {
    language: "Solidity",
    sources: { "Contracts.sol": { content } },
    settings: { optimizer: { enabled: true, runs: 200 }, outputSelection: { "*": { "*": ["abi", "evm.bytecode.object"] } } },
  };
  const out = JSON.parse(solc.compile(JSON.stringify(input)));
  const errs = (out.errors || []).filter((e) => e.severity === "error");
  if (errs.length) throw new Error(errs.map((e) => e.formattedMessage).join("\n"));
  const h = out.contracts["Contracts.sol"]["Harness"];
  return { abi: h.abi, bytecode: "0x" + h.evm.bytecode.object };
}

async function main() {
  const [inFile, outFile] = process.argv.slice(2);
  const data = JSON.parse(fs.readFileSync(inFile, "utf8"));
  const { abi, bytecode } = compile();
  const provider = new ethers.BrowserProvider(hre.network.provider);
  const signer = await provider.getSigner(0);
  const factory = new ethers.ContractFactory(abi, bytecode, signer);
  const result = { scenarios: [], meta: { solc: solc.version(), hardhat: require("hardhat/package.json").version, ethers: ethers.version } };
  let total = 0;
  const t0 = Date.now();
  for (const sc of data.scenarios) {
    // fresh deployment per scenario so storage growth does not mix scenarios
    const harness = await factory.deploy();
    await harness.waitForDeployment();
    const success = [];
    const gas = [];
    for (let i = 0; i < sc.pub.length; i++) {
      const tx = await harness.run(sc.pub[i], sc.liq[i]);
      const rc = await tx.wait();
      success.push(rc.logs.length > 0 ? 1 : 0); // Liquidated event only on success
      gas.push(Number(rc.gasUsed));
      total++;
    }
    result.scenarios.push({ name: sc.name, success, gas });
    process.stderr.write(`${sc.name}: ${sc.pub.length} tx done (${((Date.now() - t0) / 1000).toFixed(0)}s)\n`);
  }
  result.meta.transactions = total;
  fs.writeFileSync(outFile, JSON.stringify(result));
}
main().catch((e) => { console.error(e); process.exit(1); });
