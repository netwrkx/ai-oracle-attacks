// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

// Oracle: stores the price published by the (off-chain) ML oracle.
// Prices are integers in US cents.
contract Oracle {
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

// Lending-style contract: a position can be liquidated when the oracle price
// is below the position's liquidation price.
contract Lending {
    struct Position {
        uint256 liqPrice;
        bool active;
    }

    Oracle public oracle;
    Position[] public positions;

    event Liquidated(uint256 id, uint256 price);

    constructor(Oracle o) {
        oracle = o;
    }

    function openPosition(uint256 liqPrice) external returns (uint256 id) {
        positions.push(Position(liqPrice, true));
        return positions.length - 1;
    }

    function liquidate(uint256 id) external {
        Position storage p = positions[id];
        require(p.active, "closed");
        require(oracle.price() < p.liqPrice, "healthy");
        p.active = false;
        emit Liquidated(id, oracle.price());
    }
}

// Harness: one transaction per test case. It publishes a price, opens a position
// with the given liquidation price and tries to liquidate it.
// The Liquidated event is emitted only if the liquidation executes.
contract Harness {
    Oracle public oracle;
    Lending public lending;

    constructor() {
        oracle = new Oracle(address(this));
        lending = new Lending(oracle);
    }

    function run(uint256 publishedPrice, uint256 liqPrice) external returns (bool) {
        oracle.setPrice(publishedPrice);
        uint256 id = lending.openPosition(liqPrice);
        try lending.liquidate(id) {
            return true;
        } catch {
            return false;
        }
    }
}
