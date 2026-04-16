# dxf_fill_to_gcode.py

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import ezdxf
from shapely.geometry import Polygon as ShapelyPolygon, MultiPolygon, GeometryCollection
from shapely.geometry import JOIN_STYLE, LineString, MultiLineString


SCRIPT_DIR = Path(__file__).resolve().parent

DXF_PATH = Path(r"angle_sensor_v2-F_Cu.dxf")
GCODE_PATH = Path(r"output.gcode")

POINT_TOL_DIGITS = 6
HATCH_STEP = 0.05
MIN_SEGMENT_LENGTH = 0.001

LASER_POWER = 200
FEED_RATE = 1400
TRAVEL_RATE = 3000

OUTLINE_LASER_POWER = 180
OUTLINE_FEED_RATE = 1400

RECT_PADDING_X = 2.0
RECT_PADDING_Y = 2.0

HATCH_OFFSET = 0.06
LASER_CONTOUR_OFFSET = 0.035

# "constant" -> M3
# "adaptive" -> M4
OUTLINE_POWER_MODE = "adaptive"


@dataclass
class Point2D:
    x: float
    y: float


@dataclass
class LineSegment:
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass
class Loop:
    points: list[Point2D]


@dataclass
class Bounds:
    min_x: float
    min_y: float
    max_x: float
    max_y: float


@dataclass
class PolygonObject:
    points: list[Point2D]
    min_x: float
    min_y: float
    max_x: float
    max_y: float
    area: float
    parent_index: int | None = None
    children_indices: list[int] = field(default_factory=list)
    depth: int = 0


@dataclass
class OffsetPolygon:
    polygon: PolygonObject
    source_depth: int


@dataclass
class FillSegment:
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass
class OutlinePath:
    points: list[Point2D]


def resolve_config_path(path_value: Path) -> Path:
    if path_value.is_absolute():
        return path_value
    return SCRIPT_DIR / path_value


def point_key(x: float, y: float) -> tuple[float, float]:
    return round(x, POINT_TOL_DIGITS), round(y, POINT_TOL_DIGITS)


def points_equal(a: Point2D, b: Point2D) -> bool:
    return point_key(a.x, a.y) == point_key(b.x, b.y)


def format_coord(value: float) -> str:
    return f"{value:.3f}"


def get_outline_mode_command() -> str:
    mode = OUTLINE_POWER_MODE.strip().lower()

    if mode == "constant":
        return "M3"

    if mode == "adaptive":
        return "M4"

    raise ValueError(
        f"Unsupported OUTLINE_POWER_MODE={OUTLINE_POWER_MODE!r}. "
        f"Use 'constant' or 'adaptive'."
    )


def load_lines_from_dxf(dxf_path: Path) -> list[LineSegment]:
    if not dxf_path.exists():
        raise FileNotFoundError(f"DXF file not found: {dxf_path}")

    doc = ezdxf.readfile(str(dxf_path))
    msp = doc.modelspace()

    lines: list[LineSegment] = []

    for entity in msp:
        if entity.dxftype() != "LINE":
            continue

        start = entity.dxf.start
        end = entity.dxf.end

        lines.append(
            LineSegment(
                x1=float(start.x),
                y1=float(start.y),
                x2=float(end.x),
                y2=float(end.y),
            )
        )

    return lines


def compute_lines_bbox(lines: list[LineSegment]) -> Bounds:
    if not lines:
        raise RuntimeError("Cannot compute bbox for empty lines list")

    xs: list[float] = []
    ys: list[float] = []

    for line in lines:
        xs.extend([line.x1, line.x2])
        ys.extend([line.y1, line.y2])

    return Bounds(
        min_x=min(xs),
        min_y=min(ys),
        max_x=max(xs),
        max_y=max(ys),
    )


def build_outer_rectangle_lines(
    bounds: Bounds,
    padding_x: float,
    padding_y: float,
) -> list[LineSegment]:
    min_x = bounds.min_x - padding_x
    min_y = bounds.min_y - padding_y
    max_x = bounds.max_x + padding_x
    max_y = bounds.max_y + padding_y

    return [
        LineSegment(min_x, min_y, max_x, min_y),
        LineSegment(max_x, min_y, max_x, max_y),
        LineSegment(max_x, max_y, min_x, max_y),
        LineSegment(min_x, max_y, min_x, min_y),
    ]


def add_outer_bounding_rectangle(
    lines: list[LineSegment],
    padding_x: float,
    padding_y: float,
) -> list[LineSegment]:
    bounds = compute_lines_bbox(lines)
    rect_lines = build_outer_rectangle_lines(bounds, padding_x, padding_y)
    return rect_lines + lines


def translate_lines(lines: list[LineSegment], dx: float, dy: float) -> list[LineSegment]:
    translated: list[LineSegment] = []

    for line in lines:
        translated.append(
            LineSegment(
                x1=line.x1 + dx,
                y1=line.y1 + dy,
                x2=line.x2 + dx,
                y2=line.y2 + dy,
            )
        )

    return translated


def translate_lines_to_local_origin(lines: list[LineSegment]) -> tuple[list[LineSegment], float, float]:
    bounds = compute_lines_bbox(lines)
    shift_x = -bounds.min_x
    shift_y = -bounds.min_y
    translated_lines = translate_lines(lines, shift_x, shift_y)
    return translated_lines, shift_x, shift_y


def build_loops_from_lines(lines: list[LineSegment]) -> list[Loop]:
    loops: list[Loop] = []

    if not lines:
        return loops

    current_points: list[Point2D] = []

    for line in lines:
        start = Point2D(line.x1, line.y1)
        end = Point2D(line.x2, line.y2)

        if not current_points:
            current_points = [start, end]
        else:
            current_last = current_points[-1]

            if not points_equal(current_last, start):
                raise RuntimeError(
                    "Non-contiguous LINE sequence found while building loops. "
                    f"Current last point: ({current_last.x}, {current_last.y}), "
                    f"next line start: ({start.x}, {start.y})"
                )

            current_points.append(end)

        if len(current_points) >= 3 and points_equal(current_points[0], current_points[-1]):
            loops.append(Loop(points=current_points.copy()))
            current_points = []

    if current_points:
        raise RuntimeError("Unclosed trailing loop found in LINE sequence")

    return loops


def compute_bbox(points: list[Point2D]) -> tuple[float, float, float, float]:
    xs = [p.x for p in points]
    ys = [p.y for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def compute_polygon_area(points: list[Point2D]) -> float:
    if len(points) < 4:
        raise RuntimeError("Loop is too short to build polygon area")

    acc = 0.0

    for i in range(len(points) - 1):
        x1 = points[i].x
        y1 = points[i].y
        x2 = points[i + 1].x
        y2 = points[i + 1].y
        acc += x1 * y2 - x2 * y1

    return abs(acc) * 0.5


def build_polygons_from_loops(loops: list[Loop]) -> list[PolygonObject]:
    polygons: list[PolygonObject] = []

    for loop in loops:
        min_x, min_y, max_x, max_y = compute_bbox(loop.points)
        area = compute_polygon_area(loop.points)

        polygons.append(
            PolygonObject(
                points=loop.points.copy(),
                min_x=min_x,
                min_y=min_y,
                max_x=max_x,
                max_y=max_y,
                area=area,
            )
        )

    return polygons


def bbox_contains_polygon(outer: PolygonObject, inner: PolygonObject) -> bool:
    return (
        outer.min_x <= inner.min_x
        and outer.min_y <= inner.min_y
        and outer.max_x >= inner.max_x
        and outer.max_y >= inner.max_y
    )


def point_in_polygon(test_point: Point2D, polygon: PolygonObject) -> bool:
    inside = False
    pts = polygon.points

    for i in range(len(pts) - 1):
        x1 = pts[i].x
        y1 = pts[i].y
        x2 = pts[i + 1].x
        y2 = pts[i + 1].y

        intersects = ((y1 > test_point.y) != (y2 > test_point.y))
        if not intersects:
            continue

        x_cross = (x2 - x1) * (test_point.y - y1) / (y2 - y1) + x1
        if test_point.x < x_cross:
            inside = not inside

    return inside


def choose_test_point(poly: PolygonObject) -> Point2D:
    return poly.points[0]


def build_polygon_hierarchy(polygons: list[PolygonObject]) -> None:
    for poly in polygons:
        poly.parent_index = None
        poly.children_indices.clear()
        poly.depth = 0

    for i, inner in enumerate(polygons):
        candidate_parents: list[tuple[int, float]] = []

        test_point = choose_test_point(inner)

        for j, outer in enumerate(polygons):
            if i == j:
                continue

            if outer.area <= inner.area:
                continue

            if not bbox_contains_polygon(outer, inner):
                continue

            if point_in_polygon(test_point, outer):
                candidate_parents.append((j, outer.area))

        if candidate_parents:
            parent_index = min(candidate_parents, key=lambda item: item[1])[0]
            inner.parent_index = parent_index

    for i, poly in enumerate(polygons):
        if poly.parent_index is not None:
            polygons[poly.parent_index].children_indices.append(i)

    assign_polygon_depths(polygons)


def assign_polygon_depths(polygons: list[PolygonObject]) -> None:
    def assign_recursive(index: int, depth: int) -> None:
        polygons[index].depth = depth
        for child_index in polygons[index].children_indices:
            assign_recursive(child_index, depth + 1)

    root_indices = [i for i, poly in enumerate(polygons) if poly.parent_index is None]
    for root_index in root_indices:
        assign_recursive(root_index, 0)


def find_global_outer_polygon_index(polygons: list[PolygonObject]) -> int:
    if not polygons:
        raise RuntimeError("No polygons available")

    return max(range(len(polygons)), key=lambda i: polygons[i].area)


def polygon_to_shapely(poly: PolygonObject) -> ShapelyPolygon:
    coords = [(p.x, p.y) for p in poly.points]
    return ShapelyPolygon(coords)


def shapely_ring_to_points(coords) -> list[Point2D]:
    return [Point2D(float(x), float(y)) for x, y in coords]


def build_polygon_object_from_points(points: list[Point2D]) -> PolygonObject:
    min_x, min_y, max_x, max_y = compute_bbox(points)
    area = compute_polygon_area(points)

    return PolygonObject(
        points=points,
        min_x=min_x,
        min_y=min_y,
        max_x=max_x,
        max_y=max_y,
        area=area,
    )


def extract_inner_polygons(polygons: list[PolygonObject]) -> list[PolygonObject]:
    global_outer_index = find_global_outer_polygon_index(polygons)

    inner_polygons: list[PolygonObject] = []

    for i, poly in enumerate(polygons):
        if i == global_outer_index:
            continue
        inner_polygons.append(poly)

    return inner_polygons


def build_offset_polygons(
    source_polygons: list[PolygonObject],
    offset_distance: float,
) -> list[OffsetPolygon]:
    offset_polygons: list[OffsetPolygon] = []

    for poly in source_polygons:
        shp = polygon_to_shapely(poly)

        offset_geom = shp.buffer(
            offset_distance,
            join_style=JOIN_STYLE.round,
        )

        if offset_geom.is_empty:
            continue

        if isinstance(offset_geom, ShapelyPolygon):
            geoms = [offset_geom]
        elif isinstance(offset_geom, MultiPolygon):
            geoms = list(offset_geom.geoms)
        else:
            continue

        for geom in geoms:
            ext_coords = list(geom.exterior.coords)
            if len(ext_coords) < 4:
                continue

            points = shapely_ring_to_points(ext_coords)
            offset_polygons.append(
                OffsetPolygon(
                    polygon=build_polygon_object_from_points(points),
                    source_depth=poly.depth,
                )
            )

    return offset_polygons


def build_burn_geometry(
    global_outer_polygon: PolygonObject,
    hatch_offset_polygons: list[OffsetPolygon],
):
    burn_geom = polygon_to_shapely(global_outer_polygon)

    for item in hatch_offset_polygons:
        shp = polygon_to_shapely(item.polygon)

        if item.source_depth % 2 == 1:
            burn_geom = burn_geom.difference(shp)
        else:
            burn_geom = burn_geom.union(shp)

    return burn_geom


def build_outline_paths_from_offset_polygons(
    offset_polygons: list[OffsetPolygon],
) -> list[OutlinePath]:
    outline_paths: list[OutlinePath] = []

    for item in offset_polygons:
        poly = item.polygon
        outline_paths.append(OutlinePath(points=poly.points.copy()))

    return outline_paths


def extract_lines_from_geometry(geom) -> list[LineString]:
    if geom.is_empty:
        return []

    if isinstance(geom, LineString):
        return [geom]

    if isinstance(geom, MultiLineString):
        return list(geom.geoms)

    if isinstance(geom, GeometryCollection):
        out: list[LineString] = []
        for g in geom.geoms:
            out.extend(extract_lines_from_geometry(g))
        return out

    return []


def build_fill_segments_from_burn_geometry(
    burn_geom,
    hatch_step: float,
) -> list[FillSegment]:
    fill_segments: list[FillSegment] = []

    if burn_geom.is_empty:
        return fill_segments

    min_x, min_y, max_x, max_y = burn_geom.bounds
    y = min_y

    while y < max_y:
        scanline = LineString([(min_x - 1.0, y), (max_x + 1.0, y)])
        clipped = burn_geom.intersection(scanline)

        lines = extract_lines_from_geometry(clipped)

        for line in lines:
            coords = list(line.coords)
            if len(coords) < 2:
                continue

            x1, y1 = coords[0]
            x2, y2 = coords[-1]

            if abs(x2 - x1) < MIN_SEGMENT_LENGTH:
                continue

            if x2 < x1:
                x1, x2 = x2, x1

            fill_segments.append(
                FillSegment(
                    x1=float(x1),
                    y1=float(y1),
                    x2=float(x2),
                    y2=float(y2),
                )
            )

        y += hatch_step

    return fill_segments


def build_gcode_header() -> list[str]:
    return [
        "; Generated by dxf_fill_to_gcode.py",
        "G21",
        "G90",
        f"G0 F{TRAVEL_RATE}",
    ]


def build_gcode_footer() -> list[str]:
    return [
        "M5",
        "G0 X0 Y0",
    ]


def group_fill_segments_by_row(
    fill_segments: list[FillSegment],
) -> tuple[list[float], dict[float, list[FillSegment]]]:
    grouped: dict[float, list[FillSegment]] = {}

    for seg in fill_segments:
        y_key = round(seg.y1, POINT_TOL_DIGITS)
        grouped.setdefault(y_key, []).append(seg)

    sorted_y_keys = sorted(grouped.keys())

    for y_key in sorted_y_keys:
        grouped[y_key].sort(key=lambda seg: seg.x1)

    return sorted_y_keys, grouped


def build_hatch_gcode(fill_segments: list[FillSegment]) -> list[str]:
    gcode_lines: list[str] = []

    if not fill_segments:
        return gcode_lines

    sorted_y_keys, grouped = group_fill_segments_by_row(fill_segments)

    global_min_x = min(seg.x1 for seg in fill_segments)
    global_max_x = max(seg.x2 for seg in fill_segments)

    gcode_lines.append("M3 S0")

    for row_index, y_key in enumerate(sorted_y_keys):
        row_segments = grouped[y_key]
        y = row_segments[0].y1

        if row_index % 2 == 0:
            gcode_lines.append(f"G0 X{format_coord(global_min_x)} Y{format_coord(y)}")
            gcode_lines.append(
                f"G1 X{format_coord(row_segments[0].x1)} F{FEED_RATE} S0"
            )

            for i, seg in enumerate(row_segments):
                gcode_lines.append(f"X{format_coord(seg.x2)} S{LASER_POWER}")

                next_start = (
                    row_segments[i + 1].x1
                    if i + 1 < len(row_segments)
                    else global_max_x
                )
                gcode_lines.append(f"X{format_coord(next_start)} S0")

        else:
            reversed_segments = list(reversed(row_segments))

            gcode_lines.append(f"G0 X{format_coord(global_max_x)} Y{format_coord(y)}")
            gcode_lines.append(
                f"G1 X{format_coord(reversed_segments[0].x2)} F{FEED_RATE} S0"
            )

            for i, seg in enumerate(reversed_segments):
                gcode_lines.append(f"X{format_coord(seg.x1)} S{LASER_POWER}")

                next_end = (
                    reversed_segments[i + 1].x2
                    if i + 1 < len(reversed_segments)
                    else global_min_x
                )
                gcode_lines.append(f"X{format_coord(next_end)} S0")

    gcode_lines.append("S0")

    return gcode_lines


def build_outline_gcode(outline_paths: list[OutlinePath]) -> list[str]:
    gcode_lines: list[str] = []

    if not outline_paths:
        return gcode_lines

    gcode_lines.append("M4")

    for path in outline_paths:
        if len(path.points) < 2:
            continue

        start = path.points[0]
        second = path.points[1]

        gcode_lines.append(f"G0 X{format_coord(start.x)} Y{format_coord(start.y)}")
        gcode_lines.append(
            f"G1 X{format_coord(second.x)} Y{format_coord(second.y)} "
            f"S{OUTLINE_LASER_POWER} F{OUTLINE_FEED_RATE}"
        )

        for pt in path.points[2:]:
            gcode_lines.append(
                f"G1 X{format_coord(pt.x)} Y{format_coord(pt.y)}"
            )

    return gcode_lines


def build_combined_gcode(
    fill_segments: list[FillSegment],
    outline_paths: list[OutlinePath],
) -> list[str]:
    gcode_lines: list[str] = []

    gcode_lines.extend(build_gcode_header())

    hatch_gcode = build_hatch_gcode(fill_segments)
    if hatch_gcode:
        gcode_lines.extend(hatch_gcode)
        gcode_lines.append("M5")

    outline_gcode = build_outline_gcode(outline_paths)
    if outline_gcode:
        gcode_lines.extend(outline_gcode)

    gcode_lines.extend(build_gcode_footer())

    return gcode_lines


def save_gcode_file(gcode_path: Path, gcode_lines: list[str]) -> None:
    gcode_path.write_text("\n".join(gcode_lines) + "\n", encoding="utf-8")


def print_lines_summary(lines: list[LineSegment]) -> None:
    print(f"Loaded LINE entities: {len(lines)}")
    preview_count = min(10, len(lines))
    print(f"First {preview_count} lines:")
    for i in range(preview_count):
        line = lines[i]
        print(
            f"  {i}: "
            f"({line.x1:.3f}, {line.y1:.3f}) -> "
            f"({line.x2:.3f}, {line.y2:.3f})"
        )


def print_loops_summary(loops: list[Loop]) -> None:
    print(f"Built loops: {len(loops)}")
    preview_count = min(10, len(loops))
    print(f"First {preview_count} loops:")
    for i in range(preview_count):
        loop = loops[i]
        print(f"  {i}: points={len(loop.points)}")
        if loop.points:
            p0 = loop.points[0]
            p1 = loop.points[-1]
            print(
                f"     start=({p0.x:.3f}, {p0.y:.3f}), "
                f"end=({p1.x:.3f}, {p1.y:.3f})"
            )


def print_polygons_summary(polygons: list[PolygonObject]) -> None:
    print(f"Built polygons: {len(polygons)}")
    preview_count = min(10, len(polygons))
    print(f"First {preview_count} polygons:")
    for i in range(preview_count):
        poly = polygons[i]
        print(
            f"  {i}: area={poly.area:.3f}, "
            f"bbox=({poly.min_x:.3f}, {poly.min_y:.3f}) -> "
            f"({poly.max_x:.3f}, {poly.max_y:.3f})"
        )


def print_polygon_hierarchy_summary(polygons: list[PolygonObject]) -> None:
    print(f"Polygon hierarchy summary: {len(polygons)} polygons")
    for i, poly in enumerate(polygons):
        print(
            f"  {i}: area={poly.area:.3f}, "
            f"parent={poly.parent_index}, "
            f"depth={poly.depth}, "
            f"children={poly.children_indices}"
        )


def print_offset_polygons_summary(name: str, polygons: list[OffsetPolygon]) -> None:
    print(f"{name}: {len(polygons)} polygons")
    preview_count = min(10, len(polygons))
    print(f"First {preview_count} polygons in {name}:")
    for i in range(preview_count):
        poly = polygons[i]
        p = poly.polygon
        print(
            f"  {i}: depth={poly.source_depth}, area={p.area:.3f}, "
            f"bbox=({p.min_x:.3f}, {p.min_y:.3f}) -> "
            f"({p.max_x:.3f}, {p.max_y:.3f})"
        )


def print_fill_segments_summary(fill_segments: list[FillSegment]) -> None:
    print(f"Fill segments: {len(fill_segments)}")
    preview_count = min(20, len(fill_segments))
    print(f"First {preview_count} fill segments:")
    for i in range(preview_count):
        seg = fill_segments[i]
        print(
            f"  {i}: "
            f"({seg.x1:.3f}, {seg.y1:.3f}) -> "
            f"({seg.x2:.3f}, {seg.y2:.3f})"
        )


def print_outline_paths_summary(outline_paths: list[OutlinePath]) -> None:
    print(f"Outline paths: {len(outline_paths)}")
    preview_count = min(10, len(outline_paths))
    print(f"First {preview_count} outline paths:")
    for i in range(preview_count):
        path = outline_paths[i]
        print(f"  {i}: points={len(path.points)}")
        if path.points:
            p0 = path.points[0]
            p1 = path.points[-1]
            print(
                f"     start=({p0.x:.3f}, {p0.y:.3f}), "
                f"end=({p1.x:.3f}, {p1.y:.3f})"
            )


def print_burn_geometry_summary(burn_geom) -> None:
    if burn_geom.is_empty:
        print("Burn geometry is empty")
        return

    min_x, min_y, max_x, max_y = burn_geom.bounds
    print(
        "Burn geometry summary: "
        f"bbox=({min_x:.3f}, {min_y:.3f}) -> ({max_x:.3f}, {max_y:.3f})"
    )


def print_gcode_summary(gcode_lines: list[str]) -> None:
    print(f"G-code lines: {len(gcode_lines)}")
    preview_count = min(20, len(gcode_lines))
    print(f"First {preview_count} G-code lines:")
    for i in range(preview_count):
        print(f"  {i}: {gcode_lines[i]}")


def main() -> int:
    dxf_path = resolve_config_path(DXF_PATH)
    gcode_path = resolve_config_path(GCODE_PATH)

    print(f"Input DXF:    {dxf_path}")
    print(f"Output GCode: {gcode_path}")

    lines = load_lines_from_dxf(dxf_path)
    lines = add_outer_bounding_rectangle(lines, RECT_PADDING_X, RECT_PADDING_Y)

    lines, shift_x, shift_y = translate_lines_to_local_origin(lines)
    print(f"Applied translation to local origin: dx={shift_x:.3f}, dy={shift_y:.3f}")

    print_lines_summary(lines)

    loops = build_loops_from_lines(lines)
    print_loops_summary(loops)

    polygons = build_polygons_from_loops(loops)
    print_polygons_summary(polygons)

    build_polygon_hierarchy(polygons)
    print_polygon_hierarchy_summary(polygons)

    global_outer_index = find_global_outer_polygon_index(polygons)
    global_outer_polygon = polygons[global_outer_index]
    print(f"Global outer polygon index: {global_outer_index}")

    inner_polygons = extract_inner_polygons(polygons)

    hatch_offset_polygons = build_offset_polygons(inner_polygons, HATCH_OFFSET)
    print_offset_polygons_summary("Hatch offset polygons", hatch_offset_polygons)

    laser_offset_polygons = build_offset_polygons(inner_polygons, LASER_CONTOUR_OFFSET)
    print_offset_polygons_summary("Laser offset polygons", laser_offset_polygons)

    burn_geom = build_burn_geometry(global_outer_polygon, hatch_offset_polygons)
    print_burn_geometry_summary(burn_geom)

    fill_segments = build_fill_segments_from_burn_geometry(burn_geom, HATCH_STEP)
    print_fill_segments_summary(fill_segments)

    outline_paths = build_outline_paths_from_offset_polygons(laser_offset_polygons)
    print_outline_paths_summary(outline_paths)

    gcode_lines = build_combined_gcode(fill_segments, outline_paths)
    print_gcode_summary(gcode_lines)

    save_gcode_file(gcode_path, gcode_lines)
    print(f"Saved G-code to: {gcode_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
