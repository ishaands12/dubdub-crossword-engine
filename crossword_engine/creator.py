"""Build and independently verify connected news crosswords."""

from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
import re

from .domain import PERSONAS, Article, Candidate, Entry, Puzzle

GRID_SIZE = 9
ENTRY_COUNT = 8
MAX_LAYOUTS = 96
MAX_LAYOUTS_PER_START = 12
MAX_STATES = 18_000

Cell = tuple[int, int]
Predict = Callable[[Candidate, str, str], float]
Rank = tuple[int, float, float, int, int, int]
DIRECTIONS = {"across": (0, 1), "down": (1, 0)}


@dataclass(frozen=True, order=True)
class Placement:
    answer: str
    row: int
    col: int
    direction: str

    def cell(self, offset: int) -> Cell:
        down, across = DIRECTIONS[self.direction]
        return self.row + down * offset, self.col + across * offset

    def cells(self) -> Iterator[Cell]:
        for offset in range(len(self.answer)):
            yield self.cell(offset)


Board = dict[Cell, tuple[str, frozenset[str]]]


def _contains_answer(text: str, answer: str) -> bool:
    tokens = re.findall(r"[A-Za-z]+", text.upper())
    for start in range(len(tokens)):
        phrase = ""
        for token in tokens[start:start + len(answer)]:
            phrase += token
            if phrase == answer:
                return True
            if not answer.startswith(phrase):
                break
    return False


def _is_grounded(candidate: Candidate) -> bool:
    if candidate.evidence not in ("headline", "body"):
        return False
    if not re.fullmatch(r"[A-Z]{3,9}", candidate.answer) or not candidate.clue.strip():
        return False
    source_text = candidate.article.title if candidate.evidence == "headline" else candidate.article.body
    return _contains_answer(source_text, candidate.answer) and not _contains_answer(candidate.clue, candidate.answer)


def _candidate_pool(articles: Sequence[Article]) -> dict[str, list[Candidate]]:
    by_answer: dict[str, list[Candidate]] = defaultdict(list)
    for article in articles:
        for term in article.terms:
            candidate = Candidate(answer=term.answer, clue=term.clue, evidence=term.evidence, article=article)
            if not _is_grounded(candidate):
                raise ValueError(f"The term {term.answer!r} has an invalid clue or is missing from its stated evidence.")
            if candidate not in by_answer[candidate.answer]:
                by_answer[candidate.answer].append(candidate)
    return dict(by_answer)


def _board_for(layout: tuple[Placement, ...]) -> Board:
    board: Board = {}
    for placement in layout:
        for point, letter in zip(placement.cells(), placement.answer, strict=True):
            _, directions = board.get(point, (letter, frozenset()))
            board[point] = (letter, directions | {placement.direction})
    return board


def _fits(placement: Placement, board: Board, bounds: tuple[int, int, int, int]) -> bool:
    if placement.cell(-1) in board or placement.cell(len(placement.answer)) in board:
        return False

    top, bottom, left, right = bounds
    end_row, end_col = placement.cell(len(placement.answer) - 1)
    height = max(bottom, end_row) - min(top, placement.row) + 1
    width = max(right, end_col) - min(left, placement.col) + 1
    if height > GRID_SIZE or width > GRID_SIZE:
        return False

    side_row, side_col = DIRECTIONS["across" if placement.direction == "down" else "down"]
    for (row, col), letter in zip(placement.cells(), placement.answer, strict=True):
        existing = board.get((row, col))
        if existing:
            existing_letter, directions = existing
            if letter != existing_letter or placement.direction in directions:
                return False
        elif (row + side_row, col + side_col) in board or (row - side_row, col - side_col) in board:
            return False
    return True


def _options(
    layout: tuple[Placement, ...],
    by_letter: dict[str, list[tuple[str, int]]],
) -> list[Placement]:
    board = _board_for(layout)
    rows, cols = zip(*board, strict=True)
    bounds = min(rows), max(rows), min(cols), max(cols)
    used = {placement.answer for placement in layout}
    tried: set[Placement] = set()
    options = []
    for (row, col), (letter, directions) in board.items():
        if len(directions) == 2:
            continue
        direction = "across" if "down" in directions else "down"
        down, across = DIRECTIONS[direction]
        for answer, offset in by_letter[letter]:
            if answer in used:
                continue
            placement = Placement(answer, row - down * offset, col - across * offset, direction)
            if placement not in tried:
                tried.add(placement)
                if _fits(placement, board, bounds):
                    options.append(placement)
    options.sort(key=lambda placement: (-len(placement.answer), placement))
    return options


def _normalized(layout: tuple[Placement, ...]) -> tuple[Placement, ...]:
    top = min(placement.row for placement in layout)
    left = min(placement.col for placement in layout)
    return tuple(sorted(
        Placement(item.answer, item.row - top, item.col - left, item.direction)
        for item in layout
    ))


def _layouts(answers: Sequence[str]) -> Iterator[tuple[Placement, ...]]:
    by_letter: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for answer in sorted(answers):
        for offset, letter in enumerate(answer):
            by_letter[letter].append((answer, offset))

    starts = sorted(answers, key=lambda answer: (-len(answer), answer))
    emitted: set[tuple[Placement, ...]] = set()
    budget_per_start = max(1, MAX_STATES // len(starts))

    for answer in starts:
        visited: set[tuple[Placement, ...]] = set()
        start_count = 0

        def extend(layout: tuple[Placement, ...]) -> Iterator[tuple[Placement, ...]]:
            if len(visited) >= budget_per_start:
                return
            normalized = _normalized(layout)
            if normalized in visited:
                return
            visited.add(normalized)
            if len(layout) == ENTRY_COUNT:
                if normalized not in emitted:
                    yield normalized
                return
            for placement in _options(normalized, by_letter):
                yield from extend((*normalized, placement))
                if len(visited) >= budget_per_start:
                    break

        for layout in extend((Placement(answer, 0, 0, "across"),)):
            emitted.add(layout)
            yield layout
            start_count += 1
            if len(emitted) >= MAX_LAYOUTS:
                return
            if start_count >= MAX_LAYOUTS_PER_START:
                break


def _neighbors(layout: tuple[Placement, ...]) -> tuple[tuple[int, ...], ...]:
    owners: dict[Cell, list[int]] = defaultdict(list)
    for index, placement in enumerate(layout):
        for point in placement.cells():
            owners[point].append(index)
    adjacency: list[set[int]] = [set() for _ in layout]
    for indexes in owners.values():
        if len(indexes) == 2:
            first, second = indexes
            adjacency[first].add(second)
            adjacency[second].add(first)
    return tuple(tuple(sorted(items)) for items in adjacency)


def _choose_candidates(
    layout: tuple[Placement, ...],
    pool: dict[str, list[Candidate]],
    predict: Predict,
) -> tuple[Rank, tuple[Candidate, ...]]:
    neighbors = _neighbors(layout)
    answers = tuple(placement.answer for placement in layout)
    crossings = sum(map(len, neighbors)) // 2
    height = max(placement.cell(len(placement.answer) - 1)[0] for placement in layout) + 1
    width = max(placement.cell(len(placement.answer) - 1)[1] for placement in layout) + 1

    def rank(candidates: list[Candidate]) -> Rank:
        leaks = sum(
            _contains_answer(candidate.clue, answer)
            for candidate in candidates
            for answer in answers
            if answer != candidate.answer
        )
        unique_sources = len({candidate.article.url for candidate in candidates})
        totals = []
        for persona in PERSONAS:
            access = ["full" if candidate.article.topic in persona.topics else "headline" for candidate in candidates]
            unaided = [predict(candidate, view, "none") for candidate, view in zip(candidates, access, strict=True)]
            predicted = 0.0
            for index, candidate in enumerate(candidates):
                # A crossing may help once one of its neighbors has been solved.
                no_crossing = 1.0
                for neighbor in neighbors[index]:
                    no_crossing *= 1 - unaided[neighbor]
                assisted = predict(candidate, access[index], "some")
                predicted += no_crossing * unaided[index] + (1 - no_crossing) * assisted
            totals.append(predicted)
        outside_band = sum(max(5.0 - total, total - 6.0, 0.0) for total in totals)
        centered = sum(abs(total - 5.5) for total in totals)
        return leaks, outside_band, centered, -unique_sources, -crossings, height * width

    chosen = [pool[placement.answer][0] for placement in layout]
    best_rank = rank(chosen)
    for index, placement in enumerate(layout):
        best = chosen[index]
        for variant in pool[placement.answer]:
            if variant == best:
                continue
            chosen[index] = variant
            variant_rank = rank(chosen)
            if variant_rank < best_rank:
                best_rank = variant_rank
                best = variant
        chosen[index] = best
    return best_rank, tuple(chosen)


def _render(
    layout: tuple[Placement, ...],
    candidates: tuple[Candidate, ...],
    news_date: str,
    puzzle_id: str,
) -> Puzzle:
    starts = sorted({(placement.row, placement.col) for placement in layout})
    numbers = {start: number for number, start in enumerate(starts, 1)}
    entries = [
        Entry(
            id=f"{numbers[placement.row, placement.col]}{placement.direction[0].upper()}",
            direction=placement.direction,
            row=placement.row + 1,
            col=placement.col + 1,
            candidate=candidate,
        )
        for placement, candidate in zip(layout, candidates, strict=True)
    ]
    entries.sort(key=lambda entry: (entry.row, entry.col, entry.direction))
    board = _board_for(layout)
    grid = tuple(
        "".join(board.get((row, col), ("#", frozenset()))[0] for col in range(GRID_SIZE))
        for row in range(GRID_SIZE)
    )
    return Puzzle(puzzle_id=puzzle_id, news_date=news_date, grid=grid, entries=tuple(entries))


def build_puzzle(articles: tuple[Article, ...], predict: Predict, *, puzzle_id: str) -> Puzzle:
    """Choose the best valid layout found under a deterministic search budget."""
    if not articles:
        raise ValueError("A puzzle requires at least one article.")
    news_date = articles[0].published_date
    if any(article.published_date != news_date for article in articles):
        raise ValueError("A puzzle requires articles from exactly one news date.")
    pool = _candidate_pool(articles)
    if len(pool) < ENTRY_COUNT:
        raise ValueError("A puzzle requires at least eight distinct grounded answers.")

    best_rank = None
    best_puzzle = None
    for layout in _layouts(tuple(pool)):
        rank, selected = _choose_candidates(layout, pool, predict)
        if best_rank is None or rank < best_rank:
            best_rank = rank
            best_puzzle = _render(layout, selected, news_date, puzzle_id)
    if best_puzzle is None:
        raise ValueError("No connected 9×9 crossword was found within the search budget.")
    validate_puzzle(best_puzzle)
    return best_puzzle


def _grid_runs(grid: Sequence[str]) -> set[Placement]:
    runs = set()
    for direction, (down, across) in DIRECTIONS.items():
        for row in range(GRID_SIZE):
            for col in range(GRID_SIZE):
                if grid[row][col] == "#":
                    continue
                if row >= down and col >= across and grid[row - down][col - across] != "#":
                    continue
                letters = []
                next_row, next_col = row, col
                while next_row < GRID_SIZE and next_col < GRID_SIZE and grid[next_row][next_col] != "#":
                    letters.append(grid[next_row][next_col])
                    next_row += down
                    next_col += across
                if len(letters) > 1:
                    runs.add(Placement("".join(letters), row, col, direction))
    return runs


def validate_puzzle(puzzle: Puzzle) -> None:
    """Verify the final grid, clues, sources, numbering, and crossing graph."""
    if len(puzzle.grid) != GRID_SIZE or any(not re.fullmatch(r"[A-Z#]{9}", row) for row in puzzle.grid):
        raise ValueError("The grid must be 9×9 with only capital letters and #.")
    if len(puzzle.entries) != ENTRY_COUNT:
        raise ValueError("The grid must contain exactly eight entries.")
    if len({entry.candidate.answer for entry in puzzle.entries}) != ENTRY_COUNT:
        raise ValueError("Every entry must have a distinct answer.")

    starts = sorted({(entry.row, entry.col) for entry in puzzle.entries})
    numbers = {start: number for number, start in enumerate(starts, 1)}
    placements = []
    for entry in puzzle.entries:
        if entry.direction not in DIRECTIONS:
            raise ValueError(f"Invalid direction for entry {entry.id}.")
        expected_id = f"{numbers[entry.row, entry.col]}{entry.direction[0].upper()}"
        if entry.id != expected_id:
            raise ValueError(f"Entry {entry.id} has incorrect crossword numbering.")
        if entry.candidate.article.published_date != puzzle.news_date or not _is_grounded(entry.candidate):
            raise ValueError(f"Entry {entry.id} must have a clue and evidence from the same news date.")
        placements.append(Placement(entry.candidate.answer, entry.row - 1, entry.col - 1, entry.direction))

    if set(placements) != _grid_runs(puzzle.grid):
        raise ValueError("The entries must match every across and down run in the grid.")
    occupancy = Counter(point for placement in placements for point in placement.cells())
    filled = {
        (row, col)
        for row, line in enumerate(puzzle.grid)
        for col, letter in enumerate(line)
        if letter != "#"
    }
    if set(occupancy) != filled:
        raise ValueError("Every filled cell must belong to an entry.")

    neighbors = _neighbors(tuple(placements))
    visited = {0}
    frontier = [0]
    while frontier:
        new_neighbors = set(neighbors[frontier.pop()]) - visited
        visited.update(new_neighbors)
        frontier.extend(new_neighbors)
    if len(visited) != ENTRY_COUNT:
        raise ValueError("All eight entries must connect through crossing letters.")
