# Literature search

This file records the searches behind the claim in the paper that no published study links a bounded
perturbation of a machine-learning oracle's input to an on-chain liquidation, with and without a defence
that the attacker knows.

## 1. Searches done

| Date | Source | Queries | Records |
|---|---|---|---|
| 3 Dec 2026 | Publisher pages, arXiv, Crossref (title match), general web | attacks on crypto and financial price-prediction models; published versions of cited preprints | `crossref_search_2026-12-03.json` |
| 9 Dec 2026 | Crossref REST API, `query.bibliographic`, from 2017, first 40 records per query screened by title | C1 to C6 below | `crossref_search_2026-12-09.json` |
| [[date]] | eLIBRARY.ru, extended search (title, abstract, keywords; with morphology) | E1 to E8 below | [[number]] records screened |
| [[date]] | Scopus, advanced search, 2017 onwards, articles and conference papers | S1 to S5 below | [[number]] records screened |

Crossref queries (9 December 2026):

* C1 `adversarial attack machine learning price oracle blockchain`
* C2 `adversarial attack cryptocurrency price prediction LSTM`
* C3 `price oracle manipulation detection machine learning decentralized finance`
* C4 `adaptive attack anomaly detection time series forecasting finance`
* C5 `oracle liquidation lending protocol price manipulation`
* C6 `adversarial robustness bitcoin ethereum forecasting model`

Relevant records found on 9 December 2026: POMABuster (IEEE S&P 2024, detection of price-oracle
manipulation from transactions), TOAD-ML (Frontiers in Blockchain 2026, a learned validator of oracle
prices), DeFiTrace (ACM TOPS 2026, transaction-level detection) and OracleGuardian (COMPSAC 2026, fuzzing
for manipulable oracles). None attacks a model that produces the oracle price or tests a defence against an
attacker who knows it.

## 2. eLIBRARY.ru queries

* E1 `оракул блокчейн манипуляция цен`
* E2 `оракул DeFi атака`
* E3 `состязательные атаки прогнозирование временных рядов`
* E4 `состязательные примеры нейронная сеть финансовый прогноз`
* E5 `прогнозирование курса криптовалют нейронная сеть устойчивость`
* E6 `обнаружение аномалий временные ряды медиана MAD`
* E7 `oracle blockchain price manipulation`
* E8 `adversarial attack cryptocurrency price prediction`

## 3. Scopus queries

* S1 `TITLE-ABS-KEY(("price oracle" OR "blockchain oracle" OR "DeFi oracle") AND (manipulat* OR attack*))`
* S2 `TITLE-ABS-KEY((adversarial W/2 (attack* OR example* OR perturbation*)) AND (cryptocurrenc* OR bitcoin OR ethereum) AND (predict* OR forecast*))`
* S3 `TITLE-ABS-KEY((adversarial W/2 (attack* OR example*)) AND ("time series" W/3 (forecast* OR regression)) AND (financ* OR stock OR price))`
* S4 `TITLE-ABS-KEY(("adaptive attack*" OR "evasion attack*") AND ("anomaly detect*" OR "input filter*" OR "input validation"))`
* S5 `TITLE-ABS-KEY((liquidation OR "lending protocol*") AND oracle AND (DeFi OR "decentralized finance"))`

## 4. Results of the eLIBRARY.ru and Scopus searches

| Query | Hits | Screened | Relevant (author, year, title, DOI) |
|---|---|---|---|
| E1 to E8 | [[ ]] | [[ ]] | [[ ]] |
| S1 to S5 | [[ ]] | [[ ]] | [[ ]] |
