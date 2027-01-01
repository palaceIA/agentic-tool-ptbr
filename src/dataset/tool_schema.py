import re
import json 

from pathlib import Path

def read_jsonl(path : Path) -> list[dict] : 
    if not path.exists() : 
        raise FileNotFoundError(
            f"'{path}' não existe. Rode ./download.sh antes."
        )
    with open(path , encoding="utf-8") as file : 
        return [json.loads(line) for line in file if line.strip()]


class ToolSchema : 
    """Converte as ferramentas de cada fonte para o JSON Schema."""
    TYPES = {
        "str" : "string" , 
        "int" : "integer" , 
        "float" : "number" , 
        "bool" : "boolean" , 
        "dict" : "object" , 
        "list" : "array" , 
        "tuple" : "array" , 
        "set" : "array" , 
        "callable" : "string" , 
        "any" : "string"
    }

    @classmethod
    def to_tool(cls , item : dict) -> dict : 
        function = item.get("function" , item)
        parameters = function.get("parameters") or {}
        if isinstance(parameters.get("type") , str) : 
            schema = dict(parameters)
            # o when2call guarda `required` fora de `parameters`
            if function.get("required") and not schema.get("required") : 
                schema["required"] = function["required"]
        else : 
            # o xlam lista os parâmetros direto, sem o esquema em volta
            schema = {
                "type" : "object" , 
                "properties" : parameters , 
                "required" : [
                    name for name , value in parameters.items()
                    if cls.is_required(value)
                ]
            }
        return {
            "type" : "function" , 
            "function" : {
                "name" : function["name"] , 
                "description" : function.get("description") or "" , 
                "parameters" : cls.convert_types(schema)
            }
        }

    @staticmethod
    def is_required(parameter : dict) -> bool : 
        kind = parameter.get("type" , "")
        return not (
            "default" in parameter 
            or "optional" in kind 
            or "default" in kind
        )

    @classmethod
    def convert_types(cls , schema) : 
        """Troca os tipos do Python ("List[int]" , "str, optional")."""
        if isinstance(schema , list) : 
            return [cls.convert_types(item) for item in schema]
        if not isinstance(schema , dict) : 
            return schema
        return {
            key : (
                cls.convert_type(value)
                if key == "type" and isinstance(value , str)
                else cls.convert_types(value)
            )
            for key , value in schema.items()
        }

    @classmethod
    def convert_type(cls , kind : str) -> str : 
        name = re.match(r"\w*" , kind).group().lower()
        return cls.TYPES.get(name , name or "string")