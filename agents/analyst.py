import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
from spade.agent import Agent
from spade.behaviour import CyclicBehaviour
from spade.template import Template

from agents.llm_provider import get_llm_provider


# --- 1. Internal LLM Schemas (SemanticClustering & NameTopic & OrderTopics) ---
class _RawCluster(BaseModel):
    cluster_id: int = Field(description="Sequential integer ID of the semantic cluster (1, 2, ...)")
    core_concept: str = Field(description="Brief summary of the shared underlying domain concept")
    question_ids: list[int] = Field(description="List of verified question IDs belonging to this cluster")


class _SemanticClusteringResult(BaseModel):
    clusters: list[_RawCluster]


class _NamedCluster(BaseModel):
    cluster_id: int = Field(description="Matching cluster_id from the input clusters")
    topic_label: str = Field(
        description="Concise, non-empty canonical topic label in the same language as the questions"
    )
    description: str = Field(
        description="One-sentence summary of what questions in this topic test"
    )


class _NameTopicResult(BaseModel):
    named_clusters: list[_NamedCluster]


class _OrderTopicsResult(BaseModel):
    ordered_topic_labels: list[str] = Field(
        description="Exact list of topic_label strings ordered according to the user preferences"
    )


# --- 2. Output Artifact Schemas (topicGroups & topicOrder) ---
class TopicGroup(BaseModel):
    topic_label: str
    description: str
    question_count: int
    total_points: float
    questions: list[dict[str, Any]]


class AnalystOutput(BaseModel):
    role: str = "ANALYST"
    total_topics: int
    total_questions: int
    topicGroups: list[TopicGroup]
    topicOrder: list[str] | None = None


# --- 3. ANALYST Agent Implementation ---
class AnalystAgent(Agent):
    CLUSTERING_PROMPT = (
        "You are executing the SemanticClustering activity of the ANALYST role in an educational "
        "multi-agent system.\n"
        "Rules:\n"
        "1. Cluster the supplied verifiedQuestions purely by their underlying semantic concept, theory, "
        "architecture, or protocol—NOT by question format or superficial wording.\n"
        "2. Assign every provided question 'id' to strictly ONE cluster (no duplicates, no omissions).\n"
        "3. Respect any clustering hints provided in preferences (such as target topic granularity)."
    )

    NAMING_PROMPT = (
        "You are executing the NameTopic activity of the ANALYST role.\n"
        "Rules:\n"
        "1. For each semantic cluster, generate a clear, concise, non-empty 'topic_label' and a "
        "one-sentence 'description'.\n"
        "2. Preserve the original language of the questions (e.g., Polish for Polish questions, "
        "English for English questions). Do NOT translate.\n"
        "3. Every cluster MUST receive a distinct, non-null 'topic_label'."
    )

    ORDERING_PROMPT = (
        "You are executing the OrderTopics activity of the ANALYST role.\n"
        "Order the provided topic labels according to the supplied preferences (e.g., from foundational "
        "concepts to advanced applications, or by the specified curriculum criteria). "
        "Return every input topic_label exactly once without renaming."
    )

    def __init__(self, jid: str, password: str):
        super().__init__(jid, password, verify_security=False)
        self.llm = get_llm_provider()

    # --- Permissions: Read supplied verifiedQuestions & preferences ---
    @staticmethod
    def _parse_analysis_request(body: str) -> tuple[list[dict[str, Any]], dict[str, Any], Path]: # returning a tuple of (verified_questions, preferences, out_file)
        data = json.loads(body.strip())
        preferences: dict[str, Any] = data.get("preferences") or {}

        # Supports either an inline list of verifiedQuestions or a file path reference
        if "verifiedQuestions" in data and isinstance(data["verifiedQuestions"], list):
            raw_questions = data["verifiedQuestions"]
        else:
            raw_path = (
                data.get("verified_questions_path")
                or data.get("input_path")
                or data.get("file_path")
            )
            if not raw_path:
                raise ValueError(
                    "AnalysisRequest must supply 'verifiedQuestions' or 'verified_questions_path'."
                )
            input_path = Path(raw_path)
            if not input_path.exists():
                raise FileNotFoundError(f"Verified questions file not found: {input_path}")
            file_payload = json.loads(input_path.read_text(encoding="utf-8"))
            raw_questions = file_payload.get("questions", [])

        verified_questions = [q for q in raw_questions if q.get("verified", True) is not False]
        if not verified_questions:
            raise ValueError("Supplied verifiedQuestions list is empty.")

        custom_output = data.get("output_path")
        if custom_output:
            out_file = Path(custom_output)
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_file = Path("results") / f"topic_groups_{timestamp}.json"

        return verified_questions, preferences, out_file

    # --- Activity 1: SemanticClustering ---
    async def _semantic_clustering(
        self,
        verified_questions: list[dict[str, Any]],
        preferences: dict[str, Any],
    ) -> list[_RawCluster]:
        compact_questions = [
            {
                "id": q["id"],
                "question": q["question"],
                "options": q.get("options"),
                "answer": q.get("answer"),
            }
            for q in verified_questions
        ]
        pref_hint = ""
        if preferences:
            pref_hint = f"\nSupplied preferences: {json.dumps(preferences, ensure_ascii=False)}\n"

        raw_json = await self.llm.generate(
            system_prompt=self.CLUSTERING_PROMPT,
            user_prompt=(
                f"{pref_hint}\nCluster these verifiedQuestions by semantic meaning:\n"
                + json.dumps(compact_questions, ensure_ascii=False, indent=2)
            ),
            response_schema=_SemanticClusteringResult,
            temperature=0.0,
        )
        return _SemanticClusteringResult.model_validate_json(raw_json).clusters

    # --- Activity 2: NameTopic ---
    async def _name_topics(
        self,
        clusters: list[_RawCluster],
        verified_questions: list[dict[str, Any]],
    ) -> list[TopicGroup]:
        questions_by_id: dict[int, dict[str, Any]] = {int(q["id"]): q for q in verified_questions}
        assigned_ids: set[int] = set()
        sanitized_clusters: list[dict[str, Any]] = []

        # Enforce single-membership during cluster assembly (Safety: groupCount(q) <= 1)
        for idx, cluster in enumerate(clusters, start=1):
            member_questions: list[dict[str, Any]] = []
            for q_id in cluster.question_ids:
                if q_id in questions_by_id and q_id not in assigned_ids:
                    assigned_ids.add(q_id)
                    member_questions.append(dict(questions_by_id[q_id]))

            if member_questions:
                sanitized_clusters.append(
                    {
                        "cluster_id": idx,
                        "core_concept": cluster.core_concept,
                        "sample_questions": [q["question"] for q in member_questions[:3]],
                        "_members": member_questions,
                    }
                )

        # Catch any omitted verified question so groupCount(q) == 1 for all q
        unassigned = [q for q_id, q in questions_by_id.items() if q_id not in assigned_ids]
        if unassigned:
            sanitized_clusters.append(
                {
                    "cluster_id": len(sanitized_clusters) + 1,
                    "core_concept": "Additional unclustered domain concepts",
                    "sample_questions": [q["question"] for q in unassigned[:3]],
                    "_members": [dict(q) for q in unassigned],
                }
            )

        naming_input = [
            {
                "cluster_id": c["cluster_id"],
                "core_concept": c["core_concept"],
                "sample_questions": c["sample_questions"],
            }
            for c in sanitized_clusters
        ]

        raw_naming = await self.llm.generate(
            system_prompt=self.NAMING_PROMPT,
            user_prompt=(
                "Assign a canonical topic_label and description to each cluster:\n"
                + json.dumps(naming_input, ensure_ascii=False, indent=2)
            ),
            response_schema=_NameTopicResult,
            temperature=0.0,
        )
        named_map = {
            item.cluster_id: item
            for item in _NameTopicResult.model_validate_json(raw_naming).named_clusters
        }

        topic_groups: list[TopicGroup] = []
        used_labels: set[str] = set()

        for c in sanitized_clusters:
            cid = c["cluster_id"]
            named = named_map.get(cid)
            raw_label = (named.topic_label if named else c["core_concept"]) or ""
            label = raw_label.strip() or f"Topic {cid}"

            # Guarantee unique, non-null topicLabel(g)
            if label in used_labels:
                label = f"{label} ({cid})"
            used_labels.add(label)

            description = (
                named.description.strip()
                if (named and named.description and named.description.strip())
                else c["core_concept"].strip() or label
            )

            members: list[dict[str, Any]] = c["_members"]
            for q in members:
                q["topic_label"] = label

            total_pts = round(sum(float(q.get("points") or 0.0) for q in members), 2)
            topic_groups.append(
                TopicGroup(
                    topic_label=label,
                    description=description,
                    question_count=len(members),
                    total_points=total_pts,
                    questions=members,
                )
            )

        return topic_groups

    # --- Activity 3 (Optional): [OrderTopics] ---
    @staticmethod
    def _should_order_topics(preferences: dict[str, Any]) -> bool:
        if not preferences:
            return False
        if preferences.get("order_topics") is True:
            return True
        return bool(preferences.get("ordering_criteria") or preferences.get("order_by"))

    async def _order_topics(
        self,
        topic_groups: list[TopicGroup],
        preferences: dict[str, Any],
    ) -> tuple[list[TopicGroup], list[str]]:
        if len(topic_groups) <= 1:
            return topic_groups, [g.topic_label for g in topic_groups]

        order_by = str(preferences.get("order_by", "")).lower()
        if order_by == "points_desc":
            ordered = sorted(topic_groups, key=lambda g: g.total_points, reverse=True)
            return ordered, [g.topic_label for g in ordered]
        if order_by == "question_count_desc":
            ordered = sorted(topic_groups, key=lambda g: g.question_count, reverse=True)
            return ordered, [g.topic_label for g in ordered]

        criteria = preferences.get("ordering_criteria") or preferences.get("order_by") or (
            "Order topics logically from foundational concepts to advanced mechanisms."
        )
        summary = [
            {
                "topic_label": g.topic_label,
                "description": g.description,
                "question_count": g.question_count,
                "total_points": g.total_points,
            }
            for g in topic_groups
        ]

        raw_order = await self.llm.generate(
            system_prompt=self.ORDERING_PROMPT,
            user_prompt=(
                f"Ordering criteria: {criteria}\n\n"
                f"Topics to order:\n{json.dumps(summary, ensure_ascii=False, indent=2)}"
            ),
            response_schema=_OrderTopicsResult,
            temperature=0.0,
        )
        requested_labels = _OrderTopicsResult.model_validate_json(raw_order).ordered_topic_labels

        groups_by_label = {g.topic_label: g for g in topic_groups}
        ordered_groups: list[TopicGroup] = []
        seen: set[str] = set()

        for lbl in requested_labels:
            if lbl in groups_by_label and lbl not in seen:
                seen.add(lbl)
                ordered_groups.append(groups_by_label[lbl])

        # Preserve any topic not returned by the LLM
        for g in topic_groups:
            if g.topic_label not in seen:
                seen.add(g.topic_label)
                ordered_groups.append(g)

        return ordered_groups, [g.topic_label for g in ordered_groups]

    # --- Safety Invariant Verification ---
    @staticmethod
    def _assert_safety_invariants(
        verified_questions: list[dict[str, Any]],
        topic_groups: list[TopicGroup],
    ) -> None:
        # Safety 1: \forall{q} \in verifiedQuestions: groupCount(q) = 1
        expected_ids = [int(q["id"]) for q in verified_questions]
        assigned_counts = Counter(
            int(q["id"]) for group in topic_groups for q in group.questions
        )
        for q_id in expected_ids:
            if assigned_counts[q_id] != 1:
                raise RuntimeError(
                    f"Safety violation: groupCount(q={q_id}) = {assigned_counts[q_id]} (expected 1)."
                )
        if len(assigned_counts) != len(expected_ids):
            raise RuntimeError("Safety violation: unexpected question ID found in topicGroups.")

        # Safety 2: ∀g ∈ topicGroups: topicLabel(g) ≠ NULL
        for idx, group in enumerate(topic_groups):
            if group.topic_label is None or not group.topic_label.strip():
                raise RuntimeError(f"Safety violation: topicLabel(g[{idx}]) is NULL or empty.")

    # --- Liveness: (AnalysisRequest . SemanticClustering . NameTopic . [OrderTopics] . ReturnGroups)ω ---
    class AnalystBehaviour(CyclicBehaviour):
        async def run(self):
            # 1. AnalysisRequest
            msg = await self.receive(timeout=10)
            if not msg:
                return

            reply = msg.make_reply()
            reply.set_metadata("protocol", "ReturnGroups")
            reply.set_metadata("language", "Format .json")

            try:
                verified_questions, preferences, out_file = self.agent._parse_analysis_request(msg.body)
                print(
                    f"[ANALYST] [AnalysisRequest] Received {len(verified_questions)} verified question(s) "
                    f"from {msg.sender}"
                )

                # 2. SemanticClustering
                print("[ANALYST] [SemanticClustering] Clustering verifiedQuestions...")
                raw_clusters = await self.agent._semantic_clustering(verified_questions, preferences)

                # 3. NameTopic
                print(f"[ANALYST] [NameTopic] Naming {len(raw_clusters)} semantic cluster(s)...")
                topic_groups = await self.agent._name_topics(raw_clusters, verified_questions)

                # 4. [OrderTopics] (optional based on supplied preferences)
                topic_order: list[str] | None = None
                if self.agent._should_order_topics(preferences):
                    print("[ANALYST] [OrderTopics] Ordering topics according to supplied preferences...")
                    topic_groups, topic_order = await self.agent._order_topics(topic_groups, preferences)

                # Verify FIPA Safety conditions before emitting ReturnGroups
                self.agent._assert_safety_invariants(verified_questions, topic_groups)

                output = AnalystOutput(
                    total_topics=len(topic_groups),
                    total_questions=len(verified_questions),
                    topicGroups=topic_groups,
                    topicOrder=topic_order,
                )

                out_file.parent.mkdir(parents=True, exist_ok=True)
                out_file.write_text(
                    json.dumps(output.model_dump(), indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )

                # 5. ReturnGroups
                reply.set_metadata("performative", "agree")
                reply.body = json.dumps(
                    {
                        "file_path": str(out_file),
                        "total_topics": output.total_topics,
                        "total_questions": output.total_questions,
                        "topicOrder": output.topicOrder,
                    },
                    ensure_ascii=False,
                )
                print(
                    f"[ANALYST] [ReturnGroups] Saved {output.total_topics} topic group(s) to {out_file}"
                )
            except Exception as e:
                print(f"[ANALYST] Error: {e}")
                reply.set_metadata("performative", "failure")
                reply.body = json.dumps({"error": str(e)}, ensure_ascii=False)

            await self.send(reply)

    async def setup(self):
        print(f"[ANALYST] Ready to work ({self.jid})")
        template = Template()
        template.set_metadata("protocol", "AnalysisRequest")
        self.add_behaviour(self.AnalystBehaviour(), template)