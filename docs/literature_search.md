# Literature search

This file records the searches behind the claim in the paper that no published study links a bounded
perturbation of a machine-learning oracle's input to an on-chain liquidation, with and without a defence
that the attacker knows.

## 1. Searches done

| Date | Source | Queries | Records |
|---|---|---|---|
| 3 Dec 2026 | Publisher pages, arXiv, Crossref (title match), general web | attacks on crypto and financial price-prediction models; published versions of cited preprints | `crossref_search_2026-12-03.json` |
| 9 Dec 2026 | Crossref REST API, `query.bibliographic`, from 2017, first 40 records per query screened by title | C1 to C6 below | `crossref_search_2026-12-09.json` |
| 10 Dec 2026 | eLIBRARY.ru, extended search, guest access (registration returned HTTP 500) | E1, E1b, E2b, E3b below | 0, 37, 12 and 403 hits; 0, 37, 12 and the first 50 screened by title |
| 16 Dec 2026 | OpenAlex (open index), from 2017, articles, conference papers and reviews, top 50 per query | S1 to S5 below, in OpenAlex syntax | 108, 43, 153, 233 and 26 hits; 50, 43, 50, 50 and 26 screened by title |

Scopus was not searched: the university has no Scopus access. The five Scopus topics were run in OpenAlex
instead; OpenAlex has no proximity operators and returns ranked results, so the queries are simplified and
are not a Scopus replica.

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

## 2. eLIBRARY.ru queries (guest access, 10 December 2026)

Run:

* E1 `оракул блокчейн манипуляция цен` (0 hits)
* E1b `оракул блокчейн` (37 hits, all screened)
* E2b `оракул DeFi` (12 hits, all screened)
* E3b `состязательные атаки` (403 hits, first 50 screened by title; two titles not seen)

Planned and not run (no further guest searches were made): `состязательные атаки прогнозирование временных
рядов`, `прогнозирование курса криптовалют нейронная сеть устойчивость`, `обнаружение аномалий временные ряды
медиана MAD`, `oracle blockchain price manipulation`, `adversarial attack cryptocurrency price prediction`.

## 3. OpenAlex queries (16 December 2026, in place of Scopus)

* S1 `("price oracle" OR "blockchain oracle" OR "DeFi oracle" OR "oracle manipulation") AND (manipulation OR attack OR attacks)`
* S2 `adversarial AND (cryptocurrency OR bitcoin OR ethereum) AND (prediction OR forecasting OR forecast)`
* S3 `adversarial AND "time series" AND (forecasting OR regression) AND (financial OR stock OR price)`
* S4 `("adaptive attack" OR "evasion attack") AND ("anomaly detection" OR "input filter" OR "input validation")`
* S5 `(liquidation OR "lending protocol") AND oracle AND (DeFi OR "decentralized finance")`

## 4. Results

| Query | Hits | Screened | Relevant to this paper |
|---|---|---|---|
| E1 | 0 | 0 | none |
| E1b `оракул блокчейн` | 37 | 37 | none attacks an ML oracle; related: Kornienko and Beksaev (2026, 2025, SVD for oracle security), Bulgakov and Gvozdevskiy (2025, oracle performance), Terovets and Kushnir (cross-chain bridges) |
| E2b `оракул DeFi` | 12 | 12 | Kolobanov (2024), security factor against price-oracle attacks, Construction Economics, No. 12, pp. 596-598: found, could not be opened, not used; Kolobanov (2024), overview of DeFi vulnerabilities (background) |
| E3b `состязательные атаки` | 403 | 50 | none on financial or price models; closest is Legashev and Zhigalov (2024), attacks on regression models in 5G |
| S1 | 108 | 50 | all about oracle manipulation or oracle design without an ML oracle; background: POMABuster, OracleGuardian, DeFiTrace, SecPLF, Deng et al., Aspembitova and Bentley, Mackinga, Eskandari et al. |
| S2 | 43 | 43 | almost all use adversarial to mean GAN-based forecasting; Sadiq et al. (2025) adds an adversarial-noise filter to an LSTM, checked by abstract, no oracle or defence tested against an adaptive attacker |
| S3 | 153 | 50 | all GAN-based financial forecasting; none attacks a forecaster |
| S4 | 233 | 50 | intrusion detection, IoT, industrial control and smart grid; none on prices; Margalit (2018), evasion of control-chart rules, checked by record, not on prices |
| S5 | 26 | 26 | closest: You et al. (2026), ML depeg predictor under oracle manipulation (abstract read; discussed in the paper); other records concern oracle latency, liquidation design and jump-diffusion scenario models |

## 5. Limits

* Scopus and institutional eLIBRARY.ru were not available; eLIBRARY.ru was searched as a guest, so hits were
  seen as titles and records, and some full texts could not be opened.
* Screening was by title, and by abstract for the records named above. Where a query had more than 50 hits,
  only the first 50 in the source's ranking were screened.
* One record (Kolobanov 2024, Construction Economics) could not be read and is not used in the argument.
* The claim in the paper is therefore limited to what these searches found: no study found in them links a
  bounded perturbation of an ML oracle's input to an on-chain liquidation.
