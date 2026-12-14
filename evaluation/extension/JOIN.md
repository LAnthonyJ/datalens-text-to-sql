# Why did JOIN accuracy fall?

In the original 128-token comparison, raw Qwen answered **15/80** join questions correctly. The two-stage model answered **6/80** correctly. Both got two right, both missed 61, and they disagreed on 17. I compared each answer against the requested fields and row multiplicity, then replayed the candidate against three SQLite fixtures.

The clearest pattern was a missing output column. **12 of the 13 regressions returned a one-column SELECT for a two-column request.** The remaining query referenced a column in an absent table. Reducing output length alone cannot fix this.

[Original questions, schemas and gold queries](../domain/confirm-db.json) · [Recorded answers](../domain/results/confirm-b-answers.jsonl) · [SQLite scorer](../domain/sql_cases.py)

## One example

The request for `db-csu_1-4` asks for the campus name and fee year for every matching fee row. The adapted model emitted the following query.

```sql
SELECT Campus FROM Campuses c WHERE c.Id=csu_fees.Campus;
```

The fee table never enters the FROM clause. SQLite cannot resolve its key. This is the reference query.

```sql
SELECT p.Campus, c.Year
FROM csu_fees AS c
JOIN Campuses AS p ON p.Id = c.Campus;
```

The reference keeps both matching rows for each campus, including a row whose year is NULL. A semijoin can check existence, but cannot supply a separate year from each match.

## All 13 regressions

These are observations about individual outputs. A single query can exhibit several errors.

| Question ID | What went wrong in the adapted answer |
|---|---|
| db-college_2-4 | EXISTS collapses matching sections and omits the section ID. |
| db-cre_Drama_Workshop_Groups-4 | A scalar subquery takes one booking and loses the workshop field. |
| db-csu_1-4 | The fee table is absent from FROM and the year is missing. |
| db-customers_and_products_contacts-4 | An invented table name prevents execution. The address ID is missing. |
| db-department_store-4 | IN checks membership and drops the address ID and repeated matches. |
| db-insurance_and_eClaims-4 | A misspelled, unbound customer table prevents resolving the key. |
| db-insurance_fnol-4 | EXISTS collapses policies to one customer and omits the policy ID. |
| db-news_report-4 | A scalar subquery discards matches and work types. |
| db-pilot_record-4 | The projection requests two fields but the pilot table is missing. |
| db-program_share-4 | The filter references an absent broadcast table and drops the program ID. |
| db-railway-4 | Returns an ID alone instead of the railway and manager ID. |
| db-school_player-4 | IN loses the nickname and changes the number of matching rows. |
| db-twitter_1-4 | A profile field appears in the filter without joining profiles. |

## All four gains

| Question ID | What went wrong in the original answer |
|---|---|
| db-body_builder-4 | The answer hit the length cap before returning an extractable statement. |
| db-candidate_poll-4 | The query selected a candidate ID and name instead of sex and poll source. |
| db-film_rank-4 | The SQL block was incomplete at the cap. |
| db-gas_company-4 | The SQL omitted the requirement to exclude unknown company IDs. |

A capped answer can still contain a valid query before the model continues with prose. The audit counts length and execution separately.

## Recheck

Run `python evaluation/domain/replay.py sql` at the repository root to verify the original 960 answers. The [controlled extension](README.md) tests a matched SQL curriculum on new synthetic schemas. These 80 historical questions serve as diagnostic cases and do not select its checkpoints.
