---
type: Runbook
title: Configure Kestrel sign-in providers
description: Configure direct and brokered OpenID Connect sign-in.
resource: /docs/deployment/oidc-sign-in.md
tags:
- docs
- deployment
- authentication
timestamp: '2026-12-19T00:00:00Z'
status: active
owner: documentation
canonical: false
generated: false
privacy: public
---

# Configure Kestrel sign-in providers

The Kestrel sign-in page lists the configured OpenID Connect providers. The existing Google environment variables still enable Google.

To add Microsoft, register a **Web** application in Entra and add the redirect URI `https://<kestrel-host>/auth/callback/microsoft`. Supply the Microsoft settings in [.env.example](../../.env.example) through the deployment environment and store the client secret in your secret manager. Use your directory's tenant ID for work or school accounts. For an app registered for personal Microsoft accounts, use `consumers` in the metadata URL.

When a provider has a fixed callback URL, sign-in uses its public scheme and host so the browser returns with the same session cookie. For a callback using Kestrel’s route layout, sign-in also follows the callback’s mount prefix.

If the reverse proxy strips the public mount prefix, configure the same prefix as the ASGI root path, for example `--root-path /console` in Uvicorn. This lets Kestrel recognize requests that already reached the public sign-in path.

Configure your reverse proxy to preserve the browser's `Host` header. If the proxy rewrites `Host`, set `KESTREL_OAUTH_TRUST_FORWARDED_HOST=true` only when all browser traffic reaches Kestrel through a trusted ingress that replaces any client-supplied `X-Forwarded-Host` with the original public authority. Kestrel uses that header only to match the configured callback host.

For a TLS-terminating reverse proxy, configure Uvicorn to accept `X-Forwarded-Proto` from the proxy's trusted addresses. Cloud Run's managed ingress already redirects public HTTP requests to HTTPS. [Uvicorn proxy settings](https://uvicorn.dev/settings/#http) · [Cloud Run HTTPS requests](https://docs.cloud.google.com/run/docs/triggering/https-request#http-to-https-redirect)

Add each Microsoft user's Entra object ID and Kestrel email to `OIDC_MICROSOFT_SUBJECT_EMAILS`. In a directory, use the **Object ID** on the user's Entra record.

With `KESTREL_REQUIRE_OAUTH=true`, list each authorized operator's Kestrel email in `KESTREL_ALLOWED_EMAILS`. An empty allowlist denies every login in this mode. Use `KESTREL_ALLOWED_EMAILS=*` to admit any user who satisfies their provider's identity requirements. Kestrel applies the same allowlist across providers.

To add another provider, append its lowercase ID to the space-separated `OIDC_PROVIDERS` value. Set the corresponding `OIDC_<ID>_METADATA_URL`, `CLIENT_ID`, `CLIENT_SECRET`, and `SUBJECT_EMAILS` settings. The subject claim defaults to `sub` and the label defaults to the title-cased ID. You can override them with `OIDC_<ID>_SUBJECT_CLAIM` and `OIDC_<ID>_LABEL`. Configure a fixed HTTPS OpenID Connect issuer that supports authorization code with S256 PKCE.

Kestrel requests `openid email profile` by default. Set `OIDC_<ID>_SCOPES` to a space-separated list if the provider needs a different set. Include `openid` and any scopes required to return the configured subject claim. Legacy Google sign-in uses verified emails and requires the `email` scope by default. When you configure `OIDC_GOOGLE_SUBJECT_EMAILS`, supply at least one subject. Legacy Google sign-in then requires a matching subject in that map.

You can expose work or school and personal Microsoft sign-in together with two provider IDs, fixed issuers, and distinct button labels. Microsoft’s `common` and `organizations` discovery endpoints use a tenant-dependent issuer. For a single sign-in option covering multiple issuers, configure a broker that issues tokens from a fixed issuer.

The production Cloud Run profile reads `KESTREL_MICROSOFT_CLIENT_ID`, `KESTREL_MICROSOFT_METADATA_URL`, and `KESTREL_MICROSOFT_REDIRECT_URI` from the GitHub `production` environment variables. Store `KESTREL_MICROSOFT_OPERATOR_MAP` and `KESTREL_ALLOWED_EMAILS` in that environment's secrets. The deployment pins the Microsoft client secret in Secret Manager. For an attended CLI deploy, supply the same values in the operator environment.

## Facebook, Amazon, Apple, and other brokered sign-ins

You can configure separate sign-in options that share one broker. Enable the upstream providers in the broker, register each option’s Kestrel callback URL, and use the broker’s metadata, client credentials, and subject IDs. Set `OIDC_<ID>_AUTHORIZATION_PARAMS` to a JSON object with string keys and values when the broker needs a routing hint. The Kestrel client owns the protocol parameters, and authorization hints are visible in the browser URL. Keep secrets in `OIDC_<ID>_CLIENT_SECRET`.

For Amazon Cognito, enable Facebook, Login with Amazon, or Sign in with Apple on the user pool app client. Use the Cognito user pool’s OpenID discovery URL for each Kestrel option. Authorize the `openid`, `email`, and `profile` scopes on the client. The following hints route to the respective upstream sign-in pages. [Cognito social identity provider setup](https://docs.aws.amazon.com/cognito/latest/developerguide/tutorial-create-user-pool-social-idp.html) · [Cognito authorization request parameters](https://docs.aws.amazon.com/cognito/latest/developerguide/authorization-endpoint.html)

| Kestrel provider ID | Authorization parameters | Kestrel callback path |
| --- | --- | --- |
| `facebook` | `{"identity_provider":"Facebook"}` | `/auth/callback/facebook` |
| `amazon` | `{"identity_provider":"LoginWithAmazon"}` | `/auth/callback/amazon` |
| `apple` | `{"identity_provider":"SignInWithApple"}` | `/auth/callback/apple` |

For a brokered GitHub sign-in, configure a GitHub identity provider with the `github` alias in Keycloak, enable the browser flow’s Identity Provider Redirector, and set `OIDC_GITHUB_AUTHORIZATION_PARAMS={"kc_idp_hint":"github"}`. Use the same setting with the appropriate alias for other Keycloak providers, such as LinkedIn. [Keycloak identity brokering](https://www.keycloak.org/docs/latest/server_admin/#_client_suggested_idp)

The token endpoint uses `client_secret_basic` by default. Set `OIDC_<ID>_TOKEN_AUTH_METHOD=client_secret_post` when the configured issuer expects credentials in the token request body.

## WhatsApp sign-in

Use a broker that verifies the user through WhatsApp before issuing an OpenID Connect identity token. For example, configure a Descope Confidential Federated OIDC Application with a hosted WhatsApp nOTP browser flow. Register the callback `https://<kestrel-host>/auth/callback/whatsapp`, append `whatsapp` to `OIDC_PROVIDERS`, set `OIDC_WHATSAPP_LABEL=WhatsApp`, and use the application’s discovery URL, credentials, and subject IDs. As with other configured providers, map each authorized broker subject to its Kestrel email in `OIDC_WHATSAPP_SUBJECT_EMAILS`. [Descope Federated OIDC applications](https://docs.descope.com/identity-federation/applications/oidc-apps) · [Descope WhatsApp nOTP](https://docs.descope.com/auth-methods/notp)
