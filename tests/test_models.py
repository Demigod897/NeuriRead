import json

# ruff: noqa: E501
from nueoro.models import AidsOutput, SentenceAdaptation, SentencesOutput

DESIGN_EXAMPLE = """
{
  "id": "s-3-4",
  "simplified": "Natural selection is the main cause of evolution. Over many generations, the fittest living things survive more often and pass on their traits to their offspring.",
  "figurative": [{"phrase": "the engine that drives", "literal": "the main cause of"}],
  "implicit": "\\"Fittest\\" means best suited to the environment, not strongest."
}
"""


def _is_valid_schema(schema: dict) -> bool:
    json.dumps(schema)
    return schema.get("type") == "object" and "properties" in schema


def test_schemas_are_json_schema():
    assert _is_valid_schema(SentencesOutput.model_json_schema())
    assert _is_valid_schema(AidsOutput.model_json_schema())


def test_design_example_parses():
    s = SentenceAdaptation.model_validate_json(DESIGN_EXAMPLE)
    assert s.figurative[0].phrase == "the engine that drives"
    SentencesOutput(sentences=[s])
