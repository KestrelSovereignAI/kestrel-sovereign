---
type: Architecture Spec
title: Rooms across group chat providers
description: How a Kestrel room can coordinate agent turns in text and voice on a single shared conversation.
status: proposed
---

# Rooms across group chat providers

**[Rooms epic #4652](https://github.com/KestrelSovereignAI/kestrel-sovereign/issues/4652)** builds on [multi-agent voice #1767](https://github.com/KestrelSovereignAI/kestrel-sovereign/issues/1767). The first useful version is a text conversation in which the second agent can respond to what the first agent actually said. Voice can be turned on halfway through without changing who gets the next turn.

## What people would see

In an existing Teams chat, a member with permission adds Ari, a Frinz companion. Kestrel creates the room and records Ari's participation. Later the member adds Bo from a Kestrel host. Bo joins the same room. A third agent from another compatible host can join in exactly the same way. A platform with one installed app can offer an **Add agents** picker or command. Every reply identifies the speaking agent.

Someone asks “Ari, propose a rollout. Bo, challenge it.” The Console shows **Ari responding · Bo next**. Once Ari's answer is released and delivered, Bo receives the shared discussion including that answer. If someone adds “Only on mobile” while Ari is speaking, the room records that constraint immediately. Bo sees it before starting. If the moderator stops the exchange, the queue stays paused.

The same interaction works in a Discord thread or a Google Chat space. The people can stay on the platform they already use. Console access to a bound room requires both an active room membership and verified current membership in the exact external audience. Selecting Ari's private chat never changes the room's speaker, and the room never inherits a private chat's history.

## What already exists

- The sibling `kestrel-rooms` package keeps an ordered, released transcript. `Room.begin` freezes it once per round. `host.broadcast` invokes the roster concurrently. `Room.release` publishes reviewed answers in roster order. This supports independent opinions. Playing those answers one by one still leaves each agent unaware of the other answers in that round.
- Keep that **round** option. Add **conversation** as a separate scheduling policy in the same room service. Preserve the existing review, withholding, uncertain-delivery recovery and audit semantics. Record the policy and exact input for each turn so historical rounds remain reproducible.
- Sovereign already [discovers channel providers](../../../kestrel_sovereign/features/channels/registry.py) through the SDK's `ChannelAdapter`. Its [inbound path](../../../kestrel_sovereign/features/channels/feature.py) currently targets individual agents. Route an explicitly bound group conversation to the room once, before individual agent dispatch. Unbound private messages retain their current route.

## Host service and storage

[The first increment](https://github.com/KestrelSovereignAI/kestrel-sovereign/issues/4653) is a local text room. Move the reviewed room logic into a versioned domain module in Sovereign. Its host service owns the only transcript. The CLI becomes a client alongside the Console, agents and channel providers. Keep the legacy store intact during migration. Validate the format before writes, migrate transactionally, and verify ordered messages, pending reviews and audit evidence before switching writers. Test interruption and retry on synthetic rooms. Mark unknown provenance explicitly. Do not let both implementations write to the same room.

Record the stable host, tenant and subject of each member and the lifetime of each membership grant from the first schema version. Start with create, list, open, post and read after a sequence cursor. Enforce an authenticated principal, host and room on access. Separate participation, moderation, roster administration and permission to publish externally. Only moderators can inspect drafts, private reasons and review decisions. The shared feed contains released messages and public status events. Recheck access at delivery.

Allocate a message position and persist its scoped request key and result in one transaction. Identical retries return the same committed result. Reject reuse with a different payload. Consumers deduplicate replay by stable message ID. Each turn freezes the exact permitted packet, context selection, cursor, roster version and scheduling policy. Refuse oversized context visibly unless an explicit selection is recorded. If an invocation may have started and the host cannot deduplicate it, pause for reconciliation. A lease alone cannot guarantee a single model call.

Local publication completes on commit. For an external reply, commit approval and the delivery obligation together. Preserve admission order and record delivery outcomes separately. While delivery is uncertain, keep admitting human posts and pause dependent agent turns. Only confirmed replies enter the next agent's context. Each speaking turn has its own increasing generation, independent of the membership grant ID. Validate it when accepting results, releasing, sending and authorizing playback. Revocation, expiry, interruption or reassignment invalidates outstanding work.

## One conversation, one room

Use a durable room ID. Bind it to an exact external destination by provider, installation or account, tenant where applicable, conversation and optional thread. Use stable platform IDs. Titles and display names can change. Keep an explicit binding version so queued work cannot be sent to a replacement destination.

By default each external conversation is separate, even when the participants match. Sharing a room between two platforms would expose each group's messages to another audience. Start with an explicitly approved summary to a named destination if that need arises. Any later live bridge needs independent consent, audience and delivery rules in each direction. Never mirror history on connection.

The host must verify the Console user's linked platform identity, current audience membership and authorized history range before listing, opening or reading a bound room. Host administration alone grants no access. If membership cannot be verified, deny access and stop any live subscription. A Console post also requires permission to publish to that destination. Identify the human author, show the audience, apply the room's review policy and deliver through the same ordered provider queue. Recheck permissions at dispatch. A post awaiting delivery stays out of shared context.

### Adding agents creates Kestrel records

Keep the platform that carries messages independent of the host that supplies each agent. A group chat provider identifies the authorized inviter and the exact audience. An agent host resolves the requested agent, verifies its owner's consent, reports privacy and retention constraints, accepts a granted turn and returns an attributable result. A Kestrel host, Frinz and a third-party compatible host all implement this same participant contract. A bot display name, a provider user ID or a typed mention alone cannot enroll an agent.

| Event | Records and behavior |
| --- | --- |
| First authorized addition | Resolve or create one room and one destination binding. Record the inviter, membership grant, agent identity, permitted history range and start position. Show the audience and identify the agent in the group. Installing an app alone never admits the entire agent roster. |
| Add one or more agents | Reuse that room. Return an outcome per requested agent. Repeated invitations and concurrent additions cannot duplicate an active membership or silently approve a refused one. A single agent works without a queue of other speakers. |
| Post and deliver | Assign a room sequence to each accepted event. Preserve the source message ID, author, revisions and delivery receipts. Each participating host records its own authorized conversation under the room ID and stable agent identity, with the specific input, output and provenance it is permitted to retain. Another agent's words stay attributed to that agent. |
| Remove, revoke or rejoin | Close the membership interval, revoke pending turns and stop future context delivery and playback. Rejoining requires a fresh grant. Exclude messages from the gap and earlier history unless separately authorized. When the last agent leaves, suspend the binding and stop ingesting chat content. |

Give each membership interval a unique grant ID. Bind its history scope, turn packets and pending work to that grant. Make enrollment atomic with uniqueness constraints on the active destination binding and on each active host-qualified identity in a room. If everyone declines, leave ingestion disabled. A new grant cannot revive work from an earlier one. Check disclosure and retention rights for the other participants' messages before sending any context to another host. Neither an invitation nor the agent owner's consent confers those rights.

For native agents use the [stable storage DID](../../architecture/AGENT_IDENTITY_CONTRACT.md) and the host's authenticated tenant scope. Frinz resolves its owner and companion ID at its own boundary. Other hosts must supply an equivalently verified stable identity and route. Do not expose internal identifiers to the group. Keep the room's shared transcript authoritative. A participant's conversation record covers only what that participant received or produced, and can reference the shared record where allowed. Never copy an entire channel into every agent's memory. Apply privacy and retention before any write. Refuse an incompatible enrollment rather than silently persisting protected content.

For native inter-agent communication, use [A2A text transport](../../diagrams/11-a2a-protocol.md) behind the participant contract. The room remains responsible for turn order and context. Other compatible hosts can implement the same contract with their own authenticated transport. No transport may bypass admission, moderation or the turn generation check.

### Provider contract

Extend the SDK contract with typed group conversation information and capability discovery. Keep connection management, inbound callbacks, delivery receipts and plugin discovery in the existing channel system. A provider handles native identities, addressing, authentication and delivery. The room owns the participants, transcript, queue, review policy and order.

| Operation | Required behavior |
| --- | --- |
| Bind | Resolve the exact destination and posting identity. Report audience visibility, permitted inbound scope, thread support and membership checks. Reject an ambiguous target. |
| Receive | Supply the destination, stable event and message IDs, revision, author ID and kind, reply parent, mentions, time and content. Report edits, removal and membership changes where supported. Distinguish a retry from an edit. |
| Send | Accept one released message, its approved destination and a stable delivery key. Preserve speaker attribution. Return the native message ID or an explicit failure or pending outcome. Never widen a failed thread reply to its parent. |
| Reconcile | Match an uncertain send against a provider receipt or lookup if supported. Otherwise pause for operator review. Never send twice to find out whether the first send worked. |

The minimum for a participating provider is reliable source identification, deduplication and replies to the approved audience. A provider with partial visibility can support explicit requests. Show **Only mentions visible** in the Console when that is all the app receives. Do not promise shared history, membership synchronization, voice or edits unless the provider supports them.

| Provider | Suggested initial binding |
| --- | --- |
| [Microsoft Teams](https://learn.microsoft.com/en-us/microsoftteams/platform/concepts/bots/bots-notifications) | One group chat or channel conversation. Start with explicit mentions. Receiving every message needs [additional consent](https://learn.microsoft.com/en-us/microsoftteams/platform/bots/how-to/conversations/channel-messages-for-bots-and-agents). |
| [Google Chat](https://developers.google.com/workspace/chat/api/reference/rest/v1/spaces.messages/create) | One space or specific thread. Require a reply to the bound thread. Use [space events](https://developers.google.com/workspace/events/guides/events-chat) only where authorized. |
| [Discord](https://docs.discord.com/developers/topics/threads) | One channel or thread. Start with [explicit commands](https://docs.discord.com/developers/interactions/overview) and check the thread's access and archive state before sending. |
| [X Chat](https://docs.x.com/xdks/python/reference/clients/chat) | One group conversation through an authorized live provider. An archive import cannot supply live delivery receipts. Public replies require a separate publication decision. |
| Other forums | One topic or reply thread. Preserve its visibility and moderation rules. Decline a binding if a provider cannot reliably address that audience. |

## Who can speak

1. **Admit once.** Authenticate the provider event, check the sender and binding, deduplicate, and append the accepted message to the room in order. Ignore echoes of Kestrel's own deliveries. A group member has permission to converse only. Tool use, data access, public posting and Council decisions have their own controls.
2. **Choose the next agent.** Honor a named addressee or the moderator's queue. A participant can request the floor, pass or withdraw. No automatic all-agent reply loop. People can post at any time. An authorized moderator can pause, interrupt or redirect. The floor controls Kestrel agents only.
3. **Grant one turn.** Persist the speaker, turn number, transcript position and expiry atomically in the room. Dispatch only the chosen agent with the authorized transcript through that position. Publish the speaker and queue to participants without invoking every waiting model. A stale worker cannot commit a reply for a newer turn.
4. **Review and release.** Keep drafts private. Retain moderator review by default. Commit the approved text and its outbound delivery record together. Track delivery separately from approval. If delivery is uncertain, reconcile it before using the answer as shared context. If a reply is withheld, never send or speak it.
5. **Hand over.** In text, proceed on confirmed delivery to the bound conversation. In live voice, also wait for the room's designated playback device to finish or explicitly flush the turn. A listener replaying an old message never blocks the room. A missing acknowledgement pauses live playback for recovery. A speaker disconnect or turn expiry invalidates that turn generation. Late text and audio from the invalidated turn cannot take the floor back. The participant can remain a member.

The [pipeline](../../../kestrel_sovereign/static/js/voice/pipeline.js) and [realtime client](../../../kestrel_sovereign/static/js/voice/realtime.js) emit `SPEAKING_STOPPED` when the provider finishes a response. Audio may still be queued. Use the [playback owner's](../../../kestrel_sovereign/static/js/voice/playback.js) `whenIdle()` or confirmed `flush()` for local playback. Tie the acknowledgement to the exact room, turn and playback device. A timeout alone cannot prove silence.

Start with one room mic for dictation and one playback queue for released replies. Show the destination and allow review before posting a transcript. Agents receive text. The Advanced mixer remains a direct-chat tool and grants no room permissions.

## Acceptance tests

Start in an existing group. [Add one agent, then several from different hosts](https://github.com/KestrelSovereignAI/kestrel-sovereign/issues/4666). Retry the invitation. Verify one room, one binding, one participation record per admitted agent and no private history. Remove and re-invite an agent. Verify its new grant excludes the gap. Test the same workflow with an independent compatible host without changing the group chat adapter. Deny an administrator outside the group, revoke audience membership during a Console session, and verify that queued posts and subsequent reads stop. Interrupt one turn, grant the same member another, and reject the first turn's late reply.

Run the example above in a local text room, then through one external provider. Repeat the incoming event twice, switch the Console to a private chat during Ari's turn, add the mobile constraint, and restart the room service before Bo starts. Verify one Ari reply, one Bo invocation with both updates, no private history and no send outside the bound thread. Repeat with voice enabled, interrupt halfway through playback, and verify that stale audio cannot resume. Run this same contract against a second provider before expanding the list.
