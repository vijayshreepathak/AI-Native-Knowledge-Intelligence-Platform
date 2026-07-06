"""Seed database with sample articles for demo."""

import asyncio
import logging
from datetime import datetime, timedelta

from app.config import get_settings
from app.core.database import AsyncSessionLocal, engine
from app.models.database import Base
from app.services.indexing.indexing_service import IndexingService

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SAMPLE_ARTICLES = [
    {
        "title": "Virat Kohli Breaks Another Record in Test Cricket",
        "content": """# Virat Kohli's Historic Achievement

Virat Kohli, often called King Kohli by his fans, has once again proven why he is considered one of the greatest batsmen in cricket history. In a stunning display at the M. Chinnaswamy Stadium in Bangalore, India, Kohli scored his 30th Test century.

## The Innings

Kohli walked in at a crucial juncture when India was struggling at 85/3. What followed was a masterclass in batting. His partnership with Rohit Sharma stabilized the innings before he took control.

The former Indian captain showed impeccable technique against both pace and spin. His cover drives were a thing of beauty, and his footwork against spin was textbook perfect.

## Records Broken

- Fastest to 30 Test centuries for India
- Most centuries in successful chases
- Highest run-scorer in the 2024 Test season

Virat Kohli continues to inspire millions of cricket fans across India and the world. His dedication to fitness and his aggressive yet calculated approach to batting have revolutionized modern cricket.""",
        "author": "Sports Desk",
        "source": "ESPN Cricinfo",
        "category": "Sports",
        "published_at": datetime.utcnow() - timedelta(days=1),
    },
    {
        "title": "Google Unveils Gemini 2.0: The Future of AI Search",
        "content": """# Google Gemini 2.0 Launch

Google has officially unveiled Gemini 2.0, its most advanced AI model yet, designed to revolutionize how we search and interact with information online. The announcement was made at Google I/O in Mountain View, California.

## Key Features

Gemini 2.0 introduces multimodal capabilities that allow users to search using text, images, and voice simultaneously. The model demonstrates significant improvements in:

- **Semantic understanding**: Better comprehension of complex queries
- **Real-time information**: Integration with live data sources
- **Code generation**: Advanced programming assistance
- **Multilingual support**: Available in 100+ languages

## Impact on Search

Sundar Pichai, CEO of Google, stated that Gemini 2.0 represents a fundamental shift in search technology. The hybrid approach combining keyword search with semantic understanding delivers unprecedented accuracy.

Microsoft and OpenAI have also been pushing boundaries in AI search, but Google's deep integration with its search infrastructure gives it a unique advantage.""",
        "author": "Tech Team",
        "source": "TechCrunch",
        "category": "Technology",
        "published_at": datetime.utcnow() - timedelta(days=2),
    },
    {
        "title": "Machine Learning Transforms Healthcare Diagnostics",
        "content": """# AI in Healthcare

Artificial intelligence and machine learning are transforming healthcare diagnostics at an unprecedented pace. Hospitals across the United States and Europe are adopting AI-powered diagnostic tools that can detect diseases earlier and more accurately than traditional methods.

## Breakthrough Applications

Researchers at Stanford University have developed an ML model that can detect skin cancer from photographs with 95% accuracy. Similarly, Google Health's DeepMind has created algorithms that can predict kidney disease up to 48 hours before it occurs.

## Natural Language Processing in Medicine

NLP technologies are being used to analyze medical records, extract relevant patient information, and assist doctors in making informed decisions. Companies like Epic Systems and Cerner are integrating these capabilities into their electronic health record platforms.

The FDA has approved over 500 AI/ML-based medical devices, signaling the mainstream adoption of these technologies in clinical settings.""",
        "author": "Dr. Sarah Chen",
        "source": "Nature Medicine",
        "category": "Health",
        "published_at": datetime.utcnow() - timedelta(days=3),
    },
    {
        "title": "Tesla Cybertruck Production Ramps Up in Texas",
        "content": """# Tesla Cybertruck Update

Tesla has significantly ramped up Cybertruck production at its Gigafactory in Austin, Texas. Elon Musk announced that the company is now producing over 1,000 units per week, marking a major milestone for the electric vehicle manufacturer.

## Production Details

The Cybertruck, first unveiled in 2019, faced numerous production delays. However, Tesla's engineering team in Austin has overcome manufacturing challenges related to the vehicle's unique stainless steel exoskeleton.

## Market Impact

Analysts at Morgan Stanley predict that the Cybertruck could capture 15% of the pickup truck market in North America within three years. Ford and Rivian are closely watching Tesla's progress as they compete in the electric truck segment.

The vehicle features Tesla's latest Full Self-Driving technology and boasts a range of over 500 miles on a single charge.""",
        "author": "Auto Reporter",
        "source": "Reuters",
        "category": "Business",
        "published_at": datetime.utcnow() - timedelta(days=4),
    },
    {
        "title": "OpenAI and Anthropic Lead the AI Safety Debate",
        "content": """# AI Safety Summit

Leading AI companies OpenAI and Anthropic are at the forefront of the global AI safety debate. At the recent AI Safety Summit in London, Sam Altman and Dario Amodei presented their visions for responsible AI development.

## Key Discussions

The summit brought together policymakers, researchers, and industry leaders to discuss:

- Alignment of AI systems with human values
- Regulation frameworks for frontier models
- Open source vs. closed source AI development
- Impact on employment and society

## Industry Response

Both OpenAI's GPT-4 and Anthropic's Claude have implemented constitutional AI approaches to improve safety. Google DeepMind and Meta AI also participated in the discussions, highlighting the industry's commitment to responsible innovation.

The European Union's AI Act serves as a template for global regulation, with the United States considering similar legislation.""",
        "author": "AI Correspondent",
        "source": "The Verge",
        "category": "Technology",
        "published_at": datetime.utcnow() - timedelta(days=5),
    },
    {
        "title": "India's Space Program Achieves Lunar South Pole Landing",
        "content": """# ISRO Chandrayaan-3 Success

The Indian Space Research Organisation (ISRO) has successfully landed Chandrayaan-3 on the lunar south pole, making India the first country to achieve this feat. The landing site is located near the Shackleton crater.

## Mission Highlights

Prime Minister Narendra Modi congratulated the ISRO team, calling it a moment of pride for all Indians. The Vikram lander and Pragyan rover have begun their scientific experiments, analyzing the lunar soil composition.

## Global Significance

NASA Administrator Bill Nelson praised ISRO's achievement, noting its importance for future Artemis missions. The lunar south pole is of particular interest because of potential water ice deposits that could support future human settlements.

China's CNSA and Russia's Roscosmos are also planning missions to the lunar south pole, making it a new frontier in space exploration.""",
        "author": "Space Editor",
        "source": "BBC News",
        "category": "Science",
        "published_at": datetime.utcnow() - timedelta(days=6),
    },
    {
        "title": "Climate Change Summit in Paris Sets New Targets",
        "content": """# Paris Climate Accord Update

World leaders gathered in Paris for an emergency climate summit, setting ambitious new targets to limit global warming to 1.5 degrees Celsius. The event brought together representatives from 195 countries.

## New Commitments

Major announcements included:

- European Union pledging 55% emissions reduction by 2030
- United States committing $100 billion in climate finance
- China announcing peak emissions timeline acceleration
- India expanding renewable energy capacity to 500 GW

## Technology Solutions

Companies like Tesla, Vestas, and First Solar showcased renewable energy technologies. Carbon capture startups including Climeworks and Carbon Engineering demonstrated scalable solutions for removing CO2 from the atmosphere.""",
        "author": "Environment Desk",
        "source": "The Guardian",
        "category": "Environment",
        "published_at": datetime.utcnow() - timedelta(days=7),
    },
    {
        "title": "Apple Vision Pro Revolutionizes Spatial Computing",
        "content": """# Apple Vision Pro Review

Apple's Vision Pro headset is redefining spatial computing with its groundbreaking mixed reality experience. Tim Cook unveiled the device at Apple Park in Cupertino, California, calling it the most advanced personal electronics device ever created.

## Features and Capabilities

The Vision Pro features:

- Dual 4K micro-OLED displays
- Advanced eye tracking and hand gesture recognition
- Spatial audio with personalized sound profiles
- Integration with the entire Apple ecosystem

## Developer Ecosystem

Developers from Meta, Microsoft, and Unity are creating applications for visionOS. Disney, NBA, and Adobe have announced native apps that take advantage of the spatial computing platform.

Early reviews praise the display quality and build construction, though the $3,499 price point remains a barrier for mass adoption.""",
        "author": "Product Review Team",
        "source": "Wired",
        "category": "Technology",
        "published_at": datetime.utcnow() - timedelta(days=8),
    },
]


async def seed():
    settings = get_settings()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    service = IndexingService(settings)
    async with AsyncSessionLocal() as session:
        for article_data in SAMPLE_ARTICLES:
            article_id, job_id = await service.index_new_article(session, **article_data)
            logger.info("Created article: %s", article_data["title"])
            await session.commit()

            async with AsyncSessionLocal() as index_session:
                success = await service.index_article(index_session, article_id, job_id)
                await index_session.commit()
                status = "indexed" if success else "failed"
                logger.info("  -> %s", status)

    logger.info("Seeding complete!")


if __name__ == "__main__":
    asyncio.run(seed())
