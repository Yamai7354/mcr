"""The cognitive modules shipped with MCR. A profile turns each one on or off."""

from mcr.contracts import Catalog
from mcr.modules.appraisal import APPRAISAL
from mcr.modules.artificial import ARTIFICIAL
from mcr.modules.attention import ATTENTION
from mcr.modules.consolidation import CONSOLIDATION
from mcr.modules.deliberation import DELIBERATION
from mcr.modules.discovery import DISCOVERY
from mcr.modules.elastic import ELASTIC
from mcr.modules.elastic_memory import ELASTIC_MEMORY
from mcr.modules.exceptions import EXCEPTIONS
from mcr.modules.field import LATENT
from mcr.modules.identity import IDENTITY
from mcr.modules.impulses import IMPULSES
from mcr.modules.initiation import INITIATION
from mcr.modules.interpretation import INTERPRETATION
from mcr.modules.interstitial import INTERSTITIAL
from mcr.modules.motivation import MOTIVATION
from mcr.modules.motives import MOTIVES
from mcr.modules.pressure import PRESSURE
from mcr.modules.recall import CUED, LINKS, SPREADING
from mcr.modules.recombination import RECOMBINATION
from mcr.modules.reconstruction import RECONSTRUCT
from mcr.modules.reflection import REFLECTION
from mcr.modules.segments import SEGMENTS
from mcr.modules.settling import SETTLING
from mcr.modules.similarity import EMBEDDING, LEXICAL
from mcr.modules.sleep import SLEEP
from mcr.modules.working import WORKING

BUILT_IN = Catalog(
    [
        *IDENTITY,
        ARTIFICIAL,
        ELASTIC,
        APPRAISAL,
        ATTENTION,
        CONSOLIDATION,
        CUED,
        DELIBERATION,
        DISCOVERY,
        EMBEDDING,
        ELASTIC_MEMORY,
        EXCEPTIONS,
        IMPULSES,
        INITIATION,
        INTERPRETATION,
        INTERSTITIAL,
        LATENT,
        LEXICAL,
        LINKS,
        MOTIVES,
        MOTIVATION,
        PRESSURE,
        RECOMBINATION,
        RECONSTRUCT,
        REFLECTION,
        SEGMENTS,
        SETTLING,
        SLEEP,
        SPREADING,
        WORKING,
    ]
)
"""Every module shipped with MCR. Being listed here does not turn a module on."""
