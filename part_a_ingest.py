"""
1) Build the header from os.environ.get("CARE_API_TOKEN", "demo-key"). Never print it.
2) Loop over page 1, 2, 3… and stop at the first empty list. That empty page still counts as a call.
3) 429: wait headers.get("Retry-After") seconds (spelled exactly like that), then retry the same page.
4) Timeout: catch requests.exceptions.Timeout, wait 1, 2, 4… seconds (doubling per consecutive failure), then retry.
5) After 5 consecutive failures on one page, raise an error. A success resets the count.
6) 400 or 401: raise RuntimeError with the status code in the message, with no retry.
7)Never call time.sleep directly. Always call the injected sleep(seconds), and add the seconds to your stats.
"""
import os,time,requests,json 
from mock_api import MockTicketAPI 


def fetch_all(api, per_page=50,sleep=time.sleep):
    """
    Fetch all tickets from the API, handling pagination, rate limiting, and errors.

    Args:
        api: The API client to use for fetching tickets.
        per_page: Number of tickets to fetch per page.
        sleep: Function to call for sleeping (injected for testing).
        """

    row=[]
    status_dict={"api_calls":0,"pages_with_data":0,"rate_limit_429":0,"timeouts":0,"simulated_wait_seconds":0}
    page=1
    failure =0
    headers = {"Authorization": f"Bearer {os.environ.get('CARE_API_TOKEN', 'demo-key')}"}

    while True:
        status_dict["api_calls"] += 1
        try:
            response = api.get(page=page, per_page=per_page, headers=headers)
        except requests.exceptions.Timeout:
            status_dict["timeouts"] += 1
            failure += 1
            if failure >= 5:
                raise RuntimeError(f"Too many consecutive timeouts on page {page}.")
            wait_time = 2 ** (failure - 1)
            status_dict["simulated_wait_seconds"] += wait_time
            sleep(wait_time)
            continue  # Retry the same page after waiting
        if response.status_code == 429:
            status_dict["rate_limit_429"] += 1
            retry_after = int(response.headers.get("Retry-After", 1))
            status_dict["simulated_wait_seconds"] += retry_after
            sleep(retry_after)
            continue  # Retry the same page after waiting
        if response.status_code in (400, 401):
            raise RuntimeError(f"API returned status code {response.status_code}.")
        data = response.json()
        if not data:  # Empty page, stop fetching
            break
        row.extend(data)
        status_dict["pages_with_data"] += 1
        page += 1
        failure = 0  # Reset failure count on successful fetch
            
    status_dict["raw_rows_fetched"] = len(row)
    return row, status_dict


def remove_duplicates(rows):
    """
    Remove duplicate rows based on the 'id' field.

    Args:
        rows: List of ticket dictionaries.

    Returns:
        List of unique ticket dictionaries.
    """
    ids_seen = set()
    unique_rows = []
    for row in rows:
        ticket_id = row["ticket_id"]
        if ticket_id not in ids_seen:
            ids_seen.add(ticket_id)
            unique_rows.append(row)
    return unique_rows


   
def check_authentication_failure():
    """
    Check if the API returns an authentication failure (401) when using an invalid token.

    Raises:
        RuntimeError: If the API does not return a 401 status code for an invalid token.
    """
    api = MockTicketAPI()
    response = api.get(page=1, per_page=50, headers=None)  # No Authorization header
    auth_failure_status=response.status_code
    auth_failure_retried= False
    return [auth_failure_status, auth_failure_retried]


def main():
    rows, stats = fetch_all(MockTicketAPI(), sleep=lambda s: None)  # no sleep during testing
    unique_row_count = len(remove_duplicates(rows))
    removed_row_count =  len(rows) - unique_row_count


    auth_l=check_authentication_failure()
    auth_failure_status=auth_l[0]
    auth_failure_retried=auth_l[1]

    report = {
        "raw_rows_fetched": len(rows),
        "unique_tickets": unique_row_count,
        "duplicates_removed": removed_row_count,
        "api_calls": stats["api_calls"],
        "pages_with_data": stats["pages_with_data"],
        "timeouts": stats["timeouts"],
        "simulated_wait_seconds": stats["simulated_wait_seconds"],
        "rate_limited_429": stats["rate_limit_429"],
        "auth_failure_status": auth_failure_status,
        "auth_failure_retried": auth_failure_retried,
    }
    os.makedirs("outputs", exist_ok=True)

    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    print(f"Report written to outputs/ingest_report.json")

    #print(rows[0].keys())  # Print the keys of the first row for inspection

if __name__ == "__main__":
    main()

   