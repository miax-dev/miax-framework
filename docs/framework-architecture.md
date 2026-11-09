# MIAX framework architecture

Status: agreed direction. It defines where reusable parts belong; it is not a
plan to build every part now. Parts are built when an assistant needs them,
placed in the correct layer and free of assistant-specific choices.

## Purpose

MIAX is a reusable framework for building AI assistants that can differ in
architecture, behaviour, personality and purpose. It does not assume one
assistant shape. It provides independent building blocks along two separate
choices: what an assistant can do (capabilities) and how it runs (hosting and
operations). An assistant is the set of blocks it selects plus its own identity.

## Assistant kinds

- **General-purpose (multi-purpose) assistants** serve many kinds of purpose and
  must be dynamic and evolvable. They warrant the full set of mechanisms:
  dynamic composition, a supervisor, a session helper and package updates.
  Roscoe is the reference example.
- **Single-purpose (specialised) assistants** serve one purpose or a related
  subset of purposes. They select only the parts they need and may use fixed
  composition without any operations layer, for example a minimal watch
  assistant, or a home-control assistant run by its host platform's own
  supervisor that receives delegated instructions from another assistant.

## Layers

```mermaid
flowchart TB
  A["Application: identity, purpose, chosen parts, policies, branding, distribution"]
  subgraph MIAX
    O["Operations (optional): supervisor, session helper, package updates, start rules"]
    H["Hosting (choose one): embedded library, or standalone runtime with control API"]
    C["Capabilities (each optional): conversation, models, tools/MCP, speech, audio, memory, events, collaboration"]
    K["Kernel: module system, fixed or dynamic composition"]
    T["Contracts: language-neutral definitions and protocols"]
  end
  A --> O & H & C
  O --> H --> K --> T
  C --> T
```

## Structural rules

1. **Contracts are language-neutral.** Definitions and protocols are specified
   as schemas and protocols so components in different languages implement the
   same contracts. Each component's language follows its role.
2. **The same modules support two composition modes.** Fixed composition lists
   modules in application code; dynamic composition loads packages through the
   Module Manager. Dynamic loading is an optional layer, not a requirement.
3. **The runtime belongs to the framework.** It hosts whatever composition the
   application supplies.
4. **Operations parts can be used separately.** A supervisor can run without an
   updater or start on login or on demand instead of at boot; the supervisor
   and session helper are each optional.
5. **The framework ships mechanisms, not product choices.** It has no default
   boot start, catalogue, update channel or required module list; the
   application decides these.
6. **Lower layers never depend on higher ones.** Parts connect only through
   contracts.

## Ownership

| MIAX owns | The application owns |
| --- | --- |
| Contracts, protocols and the module system | Identity, personality, instructions and purpose |
| The runtime and both composition modes | Which parts it uses and how they are composed |
| Optional capabilities and their adapters | Policies such as start rules, update channels and required modules |
| Optional hosting and operations components | Configuration defaults, data locations and catalogue contents |
| Client libraries for its protocols | Branding, user interfaces, packaging and distribution |

A part belongs in MIAX when it is a general mechanism with no product choices
built in, even if only some assistants use it.
