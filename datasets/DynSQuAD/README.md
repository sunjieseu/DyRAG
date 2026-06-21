# Dyn-SQuAD: Dynamic SQuAD Dataset

This is a synthetic benchmark designed to evaluate temporal reasoning capabilities in dynamic environments with explicit conflicts and retractions.

## Dataset Description

Dyn-SQuAD is a synthetic dataset created to simulate scenarios with:
- Explicit factual contradictions
- Document retractions
- Temporal evolution of knowledge
- Context inconsistency challenges

## File Structure

- `train.json`: Training set with temporal evolution examples
- `dev.json`: Development set for validation
- `test.json`: Test set for final evaluation
- `README.md`: This file

## Data Format

Each example contains:
- Question: The query to be answered
- Context: Document context with timestamped facts
- Answer: The correct answer based on the most recent valid information
- Timestamp: Temporal anchor for the query
- Retractions: List of explicitly retracted facts
- Contradictions: List of contradictory statements with timestamps

## Temporal Annotations

- Facts are annotated with timestamps to simulate knowledge evolution
- Explicit retractions are marked with metadata
- Contradictions are labeled for training the temporal reasoning components