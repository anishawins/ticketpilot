-- Analytics queries run by the pipeline. Each block starts with "-- name: <name>".

-- name: tickets_per_category
-- How is the workload spread across departments?
SELECT category,
       COUNT(*)                                   AS n_tickets,
       ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM tickets), 1) AS pct
FROM tickets
GROUP BY category
ORDER BY n_tickets DESC;

-- name: split_sizes
SELECT split, COUNT(*) AS n_tickets
FROM tickets
GROUP BY split;

-- name: accuracy_by_model
-- JOIN predictions to the true label, on the TEST set only.
SELECT p.model,
       COUNT(*)                                                AS n,
       ROUND(AVG(CASE WHEN p.predicted = t.intent THEN 1.0 ELSE 0 END), 4) AS accuracy
FROM predictions p
JOIN tickets t ON t.ticket_id = p.ticket_id
WHERE t.split = 'test'
GROUP BY p.model
ORDER BY accuracy DESC;

-- name: hardest_intents
-- Which intents does the fast model get wrong most often?
SELECT t.intent,
       COUNT(*)                                                          AS n_test,
       SUM(CASE WHEN p.predicted <> t.intent THEN 1 ELSE 0 END)          AS n_wrong,
       ROUND(AVG(CASE WHEN p.predicted = t.intent THEN 1.0 ELSE 0 END), 4) AS accuracy
FROM predictions p
JOIN tickets t ON t.ticket_id = p.ticket_id
WHERE t.split = 'test' AND p.model = 'baseline_tfidf_lr'
GROUP BY t.intent
HAVING n_wrong > 0
ORDER BY accuracy ASC
LIMIT 8;

-- name: top_confusions
-- Which (true -> predicted) pairs are confused most? A CTE keeps it readable.
WITH errors AS (
    SELECT t.intent AS true_intent, p.predicted AS predicted_intent
    FROM predictions p
    JOIN tickets t ON t.ticket_id = p.ticket_id
    WHERE t.split = 'test' AND p.model = 'baseline_tfidf_lr' AND p.predicted <> t.intent
)
SELECT true_intent, predicted_intent, COUNT(*) AS n
FROM errors
GROUP BY true_intent, predicted_intent
ORDER BY n DESC
LIMIT 8;

-- name: low_confidence_share
-- What share of test tickets does each model answer with < 70% confidence?
SELECT p.model,
       ROUND(AVG(CASE WHEN p.confidence < 0.7 THEN 1.0 ELSE 0 END), 4) AS share_low_conf,
       ROUND(AVG(CASE WHEN p.confidence < 0.7 AND p.predicted = t.intent THEN 1.0
                      WHEN p.confidence < 0.7 THEN 0.0 END), 4)          AS acc_when_low_conf
FROM predictions p
JOIN tickets t ON t.ticket_id = p.ticket_id
WHERE t.split = 'test'
GROUP BY p.model;
