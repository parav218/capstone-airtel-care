import pandas as pd
import os
from collections import Counter


SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}



def is_missing(value):
    """
    Check if a single cell value is missing (None, NaN, empty/whitespace string,
    or literal 'NA'/'NULL'/'None' strings).
    """
    if value is None or pd.isna(value):
        return True
    if isinstance(value, str) and value.strip().lower() in ("", "na", "n/a", "null", "none"):
        return True
    return False

def safe_int(x):
    """
    Safely convert a value to an integer.

    Args:
        x: The value to convert.

    Returns:
        The integer value if conversion is successful, otherwise None.
    """
    try:
        return int(x.strip())
    except (ValueError, TypeError):
        return None


def safe_float(x):
    """
    Safely convert a value to a float.

    Args:
        x: The value to convert.

    Returns:
        The float value if conversion is successful, otherwise None.
    """
    try:
        return float(x.strip())
    except (ValueError, TypeError):
        return None
def validate_record(record,schema):
    """
    This function will return a list of (field,rule) pairs . For each field in schema in the following order:
    
    Missing? If is_missing, add (field, "required") and go straight to the next field.

    Convert according to the schema's type: use safe_int for int, safe_float for float, and leave str as it is. If conversion gives None, add (field, "type") and go to the next field.
    
    Then check, in this order: min, max, allowed. Each one only applies if the schema has that key for the field. Add (field, "min") if the value is below the minimum, and so on.
"""
    violations = []

    for field, rules in schema.items():
        value =record.get(field)
        
        #Stage 1: missing values

        if is_missing(value):
            violations.append((field,"required"))
            continue

        #Stage 2: can it converted into the right type

        field_type=rules["type"]

        if field_type=="int":
            number=safe_int(value)
        elif field_type=="float":
            number =safe_float(value)
        else:
            number=value
        if number is None:
            violations.append((field,"type"))
        
            continue
        
        #Stage 3: allowed values check
        if  "min" in rules and number < rules["min"] :
            violations.append((field,"min"))
        if"max" in rules and number > rules["max"]:
            violations.append((field,"max"))
        if "allowed" in rules and number not in rules["allowed"]:
            violations.append((field,"allowed"))

    return violations


def validate_table(df, stage):
    report_rows=[]
    counter=Counter()
    rows_with_violation =0
    for record in df.to_dict("records"):
        violations= validate_record(record,SCHEMA)

        counter.update(violations)
        if violations:
            rows_with_violation +=1


    for (field,rule) , count in sorted(counter.items()):
        report_rows.append((stage,field,rule,count))
    report_rows.append((stage,"ALL","rows_with_any_violation", rows_with_violation))

    return report_rows

def main():

    #Read the raw csv file as string
    df=pd.read_csv("data/raw_subscribers.csv" ,dtype=str,keep_default_na=False)

    #Validates raw csv file using this function
    report_rows=validate_table(df,stage="raw")

    #To ensure the outputs directory exist
    os.makedirs("outputs",exist_ok=True)

    #Create a DataFrame and write to csv file
    report_df=pd.DataFrame(report_rows,columns=["stage", "field", "rule", "violations"])
    report_df.to_csv("outputs/validation_report.csv", index=False)

if __name__=="__main__":
    main()
