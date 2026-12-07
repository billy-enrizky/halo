# Credential-rotation corpus (Firecrawl v2, expanded)

Built 2026-12-07T05:11:02.768578+00:00 from official provider documentation; finalized 2026-12-07T06:03:47.111042+00:00.
Pages: 17 across 6 credential kinds; searches: 13.
Firecrawl credits: 44 (26 searches + 18 scrapes). Balance before/after: 10968 / 10924.

| Kind | Pages |
| --- | ---: |
| AWS access key ID | 3 |
| GitHub personal access token | 3 |
| Slack bot token | 2 |
| Stripe secret key | 2 |
| database password | 3 |
| private key | 4 |

## Pages

### Update access keys - AWS Identity and Access Management

- Kind: AWS access key ID
- URL: https://docs.aws.amazon.com/IAM/latest/UserGuide/id-credentials-access-keys-update.html
- Section: Updating IAM user access keys (console)
- Verbatim instruction: While the first access key is still active, create a second access key.
- Also: Use this procedure to deactivate and then replace any lost access keys with new credentials.
- Also: After you wait some period of time to make sure that all applications and tools have been updated, you can delete the first access key

### Manage access keys for IAM users - AWS Identity and Access Management

- Kind: AWS access key ID
- URL: https://docs.aws.amazon.com/IAM/latest/UserGuide/id_credentials_access-keys.html
- Section: Monitoring recommendations
- Verbatim instruction: Regularly review, update, and delete access keys as needed.
- Also: If you lose your secret access key, you must delete the access key and create a new one.

### How an IAM administrator can manage IAM user access keys - AWS Identity and Access Management

- Kind: AWS access key ID
- URL: https://docs.aws.amazon.com/IAM/latest/UserGuide/access-keys-admin-managed.html
- Section: To delete an access key for an IAM user
- Verbatim instruction: After an access key has been deactivated, if it is no longer required, delete it.
- Also: After an access key is deactivated, it can no longer be used by API calls.
- Also: IAM administrators can create, activate, deactivate, and delete the access keys associated with individual IAM users.

### Managing your personal access tokens - GitHub Docs

- Kind: GitHub personal access token
- URL: https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/managing-your-personal-access-tokens
- Section: Deleting a personal access token
- Verbatim instruction: You should delete a personal access token if it is no longer needed.
- Also: If you delete a personal access token that was used to create a deploy key, the deploy key will also be deleted.
- Also: If you find a leaked personal access token belonging to someone else, you can submit a revocation request through the REST API.

### Token expiration and revocation - GitHub Docs

- Kind: GitHub personal access token
- URL: https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/token-expiration-and-revocation
- Section: Token revoked by the user
- Verbatim instruction: You can also revoke all your credentials at once from your account settings.
- Also: You can revoke your authorization of a GitHub App or OAuth app from your account settings which will revoke any tokens associated with the app.
- Also: It is not possible to restore an expired or revoked token, you or the application will need to create a new token.
- Also: To prevent unauthorized access using exposed tokens, GitHub recommends token revocation to ensure that a token can no longer be used to authenticate to GitHub.

### Reviewing and revoking personal access tokens in your organization - GitHub Docs

- Kind: GitHub personal access token
- URL: https://docs.github.com/en/organizations/managing-programmatic-access-to-your-organization/reviewing-and-revoking-personal-access-tokens-in-your-organization
- Section: Reviewing and revoking fine-grained personal access tokens
- Verbatim instruction: To revoke access by the token to the organization, click Revoke.
- Also: Organization owners can also use the REST API to review and revoke fine-grained personal access tokens.
- Also: When a fine-grained personal access token is revoked, SSH keys created by the token will continue to work and the token will still be able to read public resources within the organization.

### API keys | Stripe Documentation

- Kind: Stripe secret key
- URL: https://docs.stripe.com/keys
- Section: Rotate an API key
- Verbatim instruction: Rotating an API key revokes it and generates a replacement key that’s ready to use immediately.
- Also: You can also schedule an API key to rotate after a certain time.

### Best practices for managing secret API keys | Stripe Documentation

- Kind: Stripe secret key
- URL: https://docs.stripe.com/keys-best-practices
- Section: Protect secret API keys
- Verbatim instruction: Rotate secret API keys periodically: Define and practice a process for rotating your Stripe API keys.
- Also: Periodic rotation confirms that you know where each key is used and that your team can replace a key on short notice.
- Also: Write down a contingency plan so that if a key is exposed or compromised, your team can respond with minimum impact on your business.

### Using token rotation | Slack Developer Docs

- Kind: Slack bot token
- URL: https://docs.slack.dev/authentication/using-token-rotation/
- Section: Refresh an access token
- Verbatim instruction: If you need to immediately revoke an access token, you can call the auth.revoke API method.
- Also: With token rotation, it expires every 12 hours.
- Also: New access and refresh tokens need to be rotated throughout the lifespan of the app for the app to continue to function.
- Also: The refresh token is then revoked, and a new refresh token is used to exchange the new expiring access token when it expires.

### auth.revoke method | Slack Developer Docs

- Kind: Slack bot token
- URL: https://docs.slack.dev/reference/methods/auth.revoke/
- Section: Usage info
- Verbatim instruction: This method revokes an access token. Use it when you no longer need a token.
- Also: Revoking a bot user token will not uninstall the bot user or the app.
- Also: It will, however, deactivate the bot user and remove its channel memberships.
- Also: The response indicates whether the token was actually revoked, using a boolean revoked field.

### PostgreSQL: Documentation: 19: ALTER ROLE

- Kind: database password
- URL: https://www.postgresql.org/docs/current/sql-alterrole.html
- Section: Examples
- Verbatim instruction: Change a role's password: ALTER ROLE davide WITH PASSWORD 'hu8jmn3';
- Also: psql contains a command \password that can be used to change a role's password without exposing the cleartext password.
- Also: Remove a role's password: ALTER ROLE davide WITH PASSWORD NULL;

### MySQL :: MySQL 8.4 Reference Manual :: 15.7.1.1 ALTER USER Statement

- Kind: database password
- URL: https://dev.mysql.com/doc/refman/8.4/en/alter-user.html
- Section: Examples
- Verbatim instruction: Change an account's password and expire it. As a result, the user must connect with the named password and choose a new one at the next connection: ALTER USER 'jeffrey'@'localhost' IDENTIFIED BY 'new_password' PASSWORD EXPIRE;
- Also: Any client who connects to the server using a nonanonymous account can change the password for that account. (In particular, you can change your own password.)
- Also: ALTER USER 'jeffrey'@'localhost' IDENTIFIED WITH caching_sha2_password BY 'new_password' PASSWORD EXPIRE INTERVAL 180 DAY FAILED_LOGIN_ATTEMPTS 3 PASSWORD_LOCK_TIME 2;

### MySQL :: MySQL 8.4 Reference Manual :: 8.2.15 Password Management

- Kind: database password
- URL: https://dev.mysql.com/doc/refman/8.4/en/password-management.html
- Section: Password expiration
- Verbatim instruction: To expire an account password manually, use the ALTER USER statement: ALTER USER 'jeffrey'@'localhost' PASSWORD EXPIRE;
- Also: Password expiration, to require passwords to be changed periodically.
- Also: This operation marks the password expired in the corresponding row in the mysql.user system table.

### Reviewing your SSH keys - GitHub Docs

- Kind: private key
- URL: https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/reviewing-your-ssh-keys
- Section: Reviewing your SSH keys
- Verbatim instruction: You can delete unauthorized (or possibly compromised) SSH keys to ensure that an attacker no longer has access to your repositories.
- Also: For those that you don't recognize, or that are out-of-date, click Delete.
- Also: If you see an SSH key you're not familiar with on GitHub, delete it immediately and contact us through the GitHub Support portal for further help.

### ssh-keygen(1) - OpenBSD manual pages

- Kind: private key
- URL: https://man.openbsd.org/ssh-keygen.1
- Section: KEY REVOCATION LISTS
- Verbatim instruction: In this mode, ssh-keygen will generate a KRL file at the location specified via the -f flag that revokes every key or certificate presented on the command line.
- Also: ssh-keygen can be used to generate and update Key Revocation Lists, and to test whether given keys have been revoked by one.
- Also: -kGenerate a KRL file.

### Rotate SSH keys - AWS Transfer Family

- Kind: private key
- URL: https://docs.aws.amazon.com/transfer/latest/userguide/keyrotation.html
- Section: Rotate SSH keys
- Verbatim instruction: For security, we recommend the best practice of rotating your SSH keys.
- Also: On the console, you can upload a new SSH public key and delete an existing SSH public key.
- Also: Using the API, you can update existing users by using the DeleteSshPublicKey API to delete a user's Secure Shell (SSH) public key and the ImportSshPublicKey API to add a new Secure Shell (SSH) public key to the user's account.

### Service account key rotation  |  Identity and Access Management (IAM)  |  Google Cloud Documentation

- Kind: private key
- URL: https://docs.cloud.google.com/iam/docs/key-rotation
- Section: Key rotation process
- Verbatim instruction: To rotate service account keys, do the following: 1. Identify the service account keys that need to be rotated. 2. Create new keys for the same service accounts. 3. Replace the existing keys with the new keys across all applications. 4. Disable the replaced keys and monitor the applications to confirm that they work as expected. 5. Delete the service account keys that were replaced.
- Also: Key rotation is the process of replacing your existing keys with new keys and then invalidating the replaced keys.
- Also: If you believe that a service account key has been compromised, we recommend that you rotate it immediately.

