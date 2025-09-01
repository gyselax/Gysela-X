"""
A script to delete all reviewdog comments. If this is run just before reviewdog, all open reviewdog comments
on a MR are due to active issues.
"""
import os
import requests

if __name__ == '__main__':
     # --- Configuration ---
    GITLAB_URL = "https://gitlab.maisondelasimulation.fr"   # Change if self-hosted
    PROJECT_ID = os.environ["CI_PROJECT_ID"]                 # Replace with your project ID
    MR_IID = os.environ["CI_MERGE_REQUEST_IID"]                         # Replace with your MR IID
    TOKEN = os.environ["REVIEWDOG_GITLAB_API_TOKEN"]         # Replace with your GitLab personal access token
    REVIEWDOG_USERNAME = "project_942_bot_355f0fa6716ffc39a7c4cf112d559d35"    # Username of the bot

    headers = {"PRIVATE-TOKEN": TOKEN}

    page = 1

    # Fetch all discussions
    url = f"{GITLAB_URL}/api/v4/projects/{PROJECT_ID}/merge_requests/{MR_IID}/discussions"

    deleted = 0
    while True:
        r = requests.get(url, headers = headers, params = {"per_page": 100, "page": page},
                         timeout=10) # 10s timeout
        r.raise_for_status()
        discussions = r.json()

        if not discussions:
            break

        for d in discussions:
            discussion_id = d["id"]

            for note in d["notes"]:
                author = note["author"]["username"]
                note_id = note["id"]

                if author == REVIEWDOG_USERNAME:
                    del_url = f"{url}/{discussion_id}/notes/{note_id}"
                    resp = requests.delete(del_url, headers=headers, timeout=10) # 10s timeout
                    if resp.status_code == 204:
                        deleted += 1
                    else:
                        print(f"Failed to delete discussion {discussion_id}: {resp.status_code} {resp.text}")

        page += 1

    print(f"Deleted {deleted} reviewdog comments")

