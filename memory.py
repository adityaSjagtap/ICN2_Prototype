import numpy as np
import time
from neo4j import GraphDatabase

class MemorySystem:
    def __init__(self, uri="bolt://127.0.0.1:7687", username="neo4j", password="TpaUj3HzD5pRQJZ"):  # Force IPv4
        """Initialize the MemorySystem with a Neo4j driver."""
        self.driver = GraphDatabase.driver(uri, auth=(username, password))
        self.tiers = MemoryTiers(self.driver)

    def retrieve(self, query):
        """Retrieve memory context for a given query from the graph."""
        start_time = time.time()
        with self.driver.session() as session:
            result = session.run(
                "MATCH (q:Query {text: $query})<-[:INTERACTS]-(u:User) RETURN u.id, q.text",
                {"query": query}
            ).data()
        retrieval_time = time.time() - start_time
        return result if result else [], retrieval_time

    def get_usage(self):
        """Estimate memory usage in MB (simplified)."""
        cache_size = len(self.tiers.cache) * 0.01  # Approx 10KB per entry
        episodic_size = len(self.tiers.episodic) * 0.02  # Approx 20KB per entry
        return cache_size + episodic_size

    def clear_database(self):
        """Clear all nodes and relationships from the database."""
        with self.driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")

    def close(self):
        """Close the Neo4j driver connection."""
        self.driver.close()

class MemoryTiers:
    def __init__(self, driver, theta=30, alpha=0.1, gamma=0.9):
        self.cache = {}
        self.episodic = []
        self.graph = driver
        self.theta = theta
        self.alpha = alpha
        self.gamma = gamma

    def compute_weight(self, impact, recurrence):
        return 1 / (1 + np.exp(-(impact + recurrence)))

    def update_triage(self, reward):
        q_current = 0.5
        q_next = 0.6
        self.theta += self.alpha * (reward + self.gamma * q_next - q_current)

    def store(self, user_id, query, impact=0.5, recurrence=0):
        weight = self.compute_weight(impact, recurrence)
        if recurrence < self.theta:
            self.cache[user_id] = (query, weight)
        else:
            self.episodic.append((user_id, query, weight))
            if recurrence > 50 and len(set(q[1] for q in self.episodic)) >= 2:
                with self.graph.session() as session:
                    session.run(
                        "CREATE (u:User {id: $id})-[:INTERACTS]->(q:Query {text: $query})",
                        {"id": user_id, "query": query}
                    )

if __name__ == "__main__":
    memory = MemorySystem("bolt://127.0.0.1:7687", "neo4j", "TpaUj3HzD5pRQJZ")  # Replace with your Neo4j password
    time.sleep(5)  # Delay to allow server to stabilize
    memory.clear_database()  # Clear database
    start_time = time.time()
    try:
        # Populate with 200 users
        for user in range(200):
            for _ in range(10):
                impact = np.random.rand()
                recurrence = np.random.randint(0, 100)
                memory.tiers.store(user, f"Query_{user}_{_}", impact, recurrence)
                memory.tiers.update_triage(reward=np.random.rand() * 0.1)

        print("\nPopulation Results:")
        print(f"  Cache Size: {len(memory.tiers.cache)}")
        print(f"  Episodic Size: {len(memory.tiers.episodic)}")
        with memory.tiers.graph.session() as session:
            graph_nodes = session.run("MATCH (n) RETURN count(n)").single()[0]
        print(f"  Graph Nodes: {graph_nodes}")
        print(f"  Updated Threshold: {memory.tiers.theta:.2f}")
        print(f"  Memory Usage: {memory.get_usage():.2f} MB")
        print(f"  Population Time: {time.time() - start_time:.2f} seconds")

        # Retrieve a sample query
        query = "Query_0_0"
        results, retrieval_time = memory.retrieve(query)
        print(f"\nRetrieval Results for '{query}':")
        print(f"  Retrieved Data: {results}")
        print(f"  Retrieval Time: {retrieval_time:.4f} seconds")
        print(f"  Number of Matches: {len(results)}")

    finally:
        memory.close()