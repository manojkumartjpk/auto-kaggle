import asyncio
import aiohttp
import sys

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000/run?url=https://www.kaggle.com/competitions/titanic"

async def fire(session, i):
    async with session.get(URL) as r:
        j = await r.json()
        print(i, j.get("job_id"))

async def main():
    async with aiohttp.ClientSession() as session:
        await asyncio.gather(*[fire(session, i) for i in range(50)])

if __name__ == "__main__":
    asyncio.run(main())
