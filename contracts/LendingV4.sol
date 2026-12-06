// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

// Richer lending model used from Stage 4 v4 on.
// Accounting only: collateral and debt are recorded, no tokens move.
// Units: price in US cents per ETH; collateral in wei; debt in "debt units",
// where 1 debt unit = 1e-4 US cent, so that debt = liqPrice x LT (in basis points)
// is an exact integer and the health check reduces exactly to price < liqPrice.

contract OracleV4 {
    address public updater;
    uint256 public price;
    uint256 public updatedAt;

    constructor(address u) {
        updater = u;
    }

    function setPrice(uint256 p) external {
        require(msg.sender == updater, "not updater");
        price = p;
        updatedAt = block.timestamp;
    }
}

contract LendingV4 {
    uint256 public constant BPS = 10_000;
    uint256 public constant LT_BPS = 8_000;           // liquidation threshold 80%
    uint256 public constant CLOSE_FACTOR_BPS = 5_000; // at most 50% of the debt repaid per liquidation
    uint256 public constant BONUS_BPS = 500;          // liquidation bonus 5%
    uint256 public constant DEBT_UNITS_PER_CENT = 10_000;

    struct Position {
        uint256 collateralWei;
        uint256 debtUnits;
        bool active;
    }

    OracleV4 public oracle;
    Position[] public positions;

    event Liquidated(uint256 id, uint256 price, uint256 repaidUnits, uint256 seizedWei);

    constructor(OracleV4 o) {
        oracle = o;
    }

    function openPosition(uint256 collateralWei, uint256 debtUnits) external returns (uint256 id) {
        positions.push(Position(collateralWei, debtUnits, true));
        return positions.length - 1;
    }

    // Collateral value weighted by the liquidation threshold, in debt units.
    // value(cents) = collateralWei * price / 1e18; in debt units x 1e4; weighted by LT_BPS / 1e4.
    function weightedCollateral(Position storage p, uint256 price) internal view returns (uint256) {
        return (p.collateralWei * price * LT_BPS) / 1e18;
    }

    // Health factor scaled by 1e18; below 1e18 the position can be liquidated.
    function healthFactor(uint256 id) external view returns (uint256) {
        Position storage p = positions[id];
        if (p.debtUnits == 0) return type(uint256).max;
        return (weightedCollateral(p, oracle.price()) * 1e18) / p.debtUnits;
    }

    function liquidate(uint256 id) external {
        Position storage p = positions[id];
        require(p.active, "closed");
        uint256 price = oracle.price();
        // Exact integer form of health factor < 1.
        require(weightedCollateral(p, price) < p.debtUnits, "healthy");
        uint256 repaid = (p.debtUnits * CLOSE_FACTOR_BPS) / BPS;
        // Collateral seized = repaid value x (1 + bonus) / price, in wei.
        uint256 seized = (repaid * (BPS + BONUS_BPS) * 1e18) / (DEBT_UNITS_PER_CENT * BPS * price);
        if (seized > p.collateralWei) seized = p.collateralWei;
        p.debtUnits -= repaid;
        p.collateralWei -= seized;
        emit Liquidated(id, price, repaid, seized);
    }
}

// One transaction per test case: publish a price, open a 1 ETH position whose debt puts its
// liquidation price at liqPrice, and try to liquidate it.
contract HarnessV4 {
    OracleV4 public oracle;
    LendingV4 public lending;

    constructor() {
        oracle = new OracleV4(address(this));
        lending = new LendingV4(oracle);
    }

    function run(uint256 publishedPrice, uint256 liqPrice) external returns (bool) {
        oracle.setPrice(publishedPrice);
        // With 1 ETH of collateral the health check is price * LT_BPS < debtUnits,
        // so debtUnits = liqPrice * LT_BPS gives liquidation exactly when price < liqPrice.
        uint256 id = lending.openPosition(1 ether, liqPrice * lending.LT_BPS());
        try lending.liquidate(id) {
            return true;
        } catch {
            return false;
        }
    }
}
