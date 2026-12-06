// Replay with the richer lending contract (contracts/LendingV4.sol).
// Usage: node onchain.js <input.json> <output.json>   (normally called by src/replay_onchain.py)
// input:  { scenarios: [ { name, pub: [int cents...], liq: [int cents...] }, ... ] }
// output: { scenarios: [ { name, success: [0/1], gas: [int], repaid: [str], seized: [str] } ], meta: {...} }
// repaid is in debt units (1e-4 US cent); seized is in wei. Both are "0" when no liquidation happened.
const fs = require("fs");
const path = require("path");
const solc = require("solc");
const { ethers } = require("ethers");
const hre = require("hardhat");

function compile() {
  const content = fs.readFileSync(path.join(__dirname, "contracts", "LendingV4.sol"), "utf8");
  const input = {
    language: "Solidity",
    sources: { "LendingV4.sol": { content } },
    settings: { optimizer: { enabled: true, runs: 200 }, outputSelection: { "*": { "*": ["abi", "evm.bytecode.object"] } } },
  };
  const out = JSON.parse(solc.compile(JSON.stringify(input)));
  const errs = (out.errors || []).filter((e) => e.severity === "error");
  if (errs.length) throw new Error(errs.map((e) => e.formattedMessage).join("\n"));
  const c = out.contracts["LendingV4.sol"];
  return { harness: c["HarnessV4"], lending: c["LendingV4"] };
}

async function main() {
  const [inFile, outFile] = process.argv.slice(2);
  const data = JSON.parse(fs.readFileSync(inFile, "utf8"));
  const { harness, lending } = compile();
  const lendIface = new ethers.Interface(lending.abi);
  const provider = new ethers.BrowserProvider(hre.network.provider);
  const signer = await provider.getSigner(0);
  const factory = new ethers.ContractFactory(harness.abi, "0x" + harness.evm.bytecode.object, signer);
  const result = { scenarios: [], meta: { contract: "HarnessV4/LendingV4", solc: solc.version(), hardhat: require("hardhat/package.json").version, ethers: ethers.version } };
  let total = 0;
  const t0 = Date.now();
  for (const sc of data.scenarios) {
    const h = await factory.deploy(); // fresh deployment per scenario
    await h.waitForDeployment();
    const success = [], gas = [], repaid = [], seized = [];
    for (let i = 0; i < sc.pub.length; i++) {
      const tx = await h.run(sc.pub[i], sc.liq[i]);
      const rc = await tx.wait();
      let ev = null;
      for (const lg of rc.logs) {
        try { const p = lendIface.parseLog(lg); if (p && p.name === "Liquidated") ev = p; } catch (e) { /* not ours */ }
      }
      success.push(ev ? 1 : 0);
      repaid.push(ev ? ev.args.repaidUnits.toString() : "0");
      seized.push(ev ? ev.args.seizedWei.toString() : "0");
      gas.push(Number(rc.gasUsed));
      total++;
    }
    result.scenarios.push({ name: sc.name, success, gas, repaid, seized });
    process.stderr.write(`${sc.name}: ${sc.pub.length} tx (${((Date.now() - t0) / 1000).toFixed(0)}s)\n`);
  }
  result.meta.transactions = total;
  result.meta.seconds = (Date.now() - t0) / 1000;
  fs.writeFileSync(outFile, JSON.stringify(result));
}
main().catch((e) => { console.error(e); process.exit(1); });
