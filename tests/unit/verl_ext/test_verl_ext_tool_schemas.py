from oumi_verl_ext.tool_episode import full_tool_schemas


def test_full_tool_schemas_replace_verls_by_name():
    skus = {"type": "array", "items": {"type": "string"}}
    full = {
        "function": {"name": "get_stock", "parameters": {"properties": {"skus": skus}}}
    }
    # verl's copy lost the array's item type.
    trimmed = {
        "function": {
            "name": "get_stock",
            "parameters": {"properties": {"skus": {"type": "array"}}},
        }
    }
    function_tool = {"function": {"name": "add"}}

    assert full_tool_schemas([full], [trimmed, function_tool]) == [full, function_tool]
