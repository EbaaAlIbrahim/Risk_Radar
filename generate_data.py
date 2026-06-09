import pandas as pd

raw_data = {
    "text": [
        "The server migration is completed successfully.",
        "CRITICAL: The database migration is completely blocked by missing network permissions.",
        "We need to schedule the weekly sync meeting for Thursday.",
        "UI development is delayed because the client hasn't approved the design wireframes yet.",
        "I am working on the bug fixes for the login page.",
        "API integration is stuck. The third-party authentication endpoint is throwing 500 errors.",
        "Don't forget to submit your weekly timesheet by Friday afternoon.",
        "Major blocker found in the payment gateway. Transactions are failing in staging.",
        "We are running low on budget for QA testing resources, which might delay launch.",
        "The documentation has been updated on the team wiki page."
    ],
    "label": [0, 1, 0, 1, 0, 1, 0, 1, 1, 0]
}

df = pd.DataFrame(raw_data)
df.to_csv("dataset.csv", index=False)
print("✅ dataset.csv successfully created!")
