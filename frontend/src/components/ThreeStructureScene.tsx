import {
  Check,
  ChevronLeft,
  ChevronRight,
  Layers,
  Maximize2,
  Minimize2,
  Pause,
  Play,
  SlidersHorizontal,
  X,
} from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { CSS2DObject, CSS2DRenderer } from 'three/examples/jsm/renderers/CSS2DRenderer.js';

import { categoryMeta } from '../lib/category';
import {
  DIFF_STATUS_COLOR,
  projectVisibleEdgeStatus,
  type DiffOverlay,
  type DiffStatus,
} from '../lib/modelDiff';
import {
  DEFAULT_LAYER_SPACING,
  MAX_LAYER_SPACING,
  MIN_LAYER_SPACING,
  explodableModuleFor,
  layoutArchitectureScene,
  layoutBranchScene3D,
  layoutExplodedModule,
  layoutModelScene3D,
  layoutTensorFocusScene,
  type ModelSceneLayout,
  type SceneNodePlacement,
} from '../lib/modelScene3D';
import { getModelTrace, listModelTraces, toErrorMessage } from '../lib/api';
import { formatCompactNumber, formatShape } from '../lib/format';
import { moduleIds, visibleRepresentative } from '../lib/graph';
import { defaultSelectionId, orderedTopLevelNodes } from '../lib/modelInsight';
import { useFullscreenElement } from '../lib/useFullscreenElement';
import type { FlowPlayback } from '../lib/useFlowPlayback';
import { useThemeStore } from '../stores/themeStore';
import { useWorkspaceStore } from '../stores/workspaceStore';
import type { ModelIR, ModelNode } from '../types/model';
import type { TraceRun, TraceTensor } from '../types/trace';
import { ScenePlaybackBar, StructureScene3D as CssStructureScene3D } from './StructureScene3D';

interface ThreeStructureSceneProps {
  ir: ModelIR;
  playback: FlowPlayback;
  diff?: DiffOverlay;
  showPlayback?: boolean;
}

type ScenePanel = 'layers' | 'appearance' | null;
type SceneMode = 'architecture' | 'explode' | 'tensor' | 'branch' | 'execution';

const SCENE_MODES: Array<{
  id: SceneMode;
  label: string;
  hint: string;
}> = [
  {
    id: 'architecture',
    label: '分层架构',
    hint: 'X 执行方向 · 阶段体积按层数与参数量放大 · 双击 Block 进入模块拆解',
  },
  {
    id: 'explode',
    label: '模块拆解',
    hint: '把选中模块的直接子节点向 3D 空间拆开',
  },
  {
    id: 'tensor',
    label: 'Tensor 立体',
    hint: '聚焦当前节点的输出张量：宽=序列维，高=特征维，深=批维',
  },
  {
    id: 'branch',
    label: '分支网络',
    hint: '沿执行方向铺开，同一分支点的多条路径沿 Z 轴展开',
  },
  {
    id: 'execution',
    label: '动态计算',
    hint: '读取真实 Trace，逐步高亮当前执行节点与张量摘要',
  },
];

interface ThreeRuntime {
  renderer: THREE.WebGLRenderer;
  labelRenderer: CSS2DRenderer;
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  controls: OrbitControls;
  content: THREE.Group;
  raycaster: THREE.Raycaster;
  pointer: THREE.Vector2;
  layout: ModelSceneLayout | null;
  labelByNode: Map<string, HTMLButtonElement>;
  hoveredNodeId: string | null;
}

const MAX_THREE_NODES = 500;

function disposeObjectTree(root: THREE.Object3D): void {
  root.traverse((object) => {
    const container = object as THREE.Object3D & { element?: HTMLElement };
    container.element?.remove?.();
    if (object instanceof THREE.InstancedMesh) object.dispose();
    const geometry = (object as THREE.Mesh).geometry as THREE.BufferGeometry | undefined;
    geometry?.dispose();
    const material = (object as THREE.Mesh).material as
      THREE.Material | THREE.Material[] | undefined;
    if (Array.isArray(material)) {
      for (const item of material) item.dispose();
    } else {
      material?.dispose();
    }
  });
}

function fitCamera(runtime: ThreeRuntime, layout: ModelSceneLayout): void {
  const { camera, controls } = runtime;
  if (layout.nodes.length === 0) {
    camera.position.set(0, 4.5, 14);
    controls.target.set(0, 0, 0);
    controls.update();
    return;
  }
  const { center, span } = layout.bounds;
  const detail = Boolean(layout.focus || layout.branchPointCount !== undefined);
  const tensor = layout.visibleTensorCount === 1;
  const direction = tensor
    ? new THREE.Vector3(0.72, 0.48, 1)
    : detail
      ? new THREE.Vector3(0.04, 0.08, 1)
      : new THREE.Vector3(0.07, 0.29, 1);
  direction.normalize();
  camera.fov = tensor ? 26 : 16;
  const margin = detail ? 1.29 : tensor ? 1.65 : 1.13;
  const distance =
    (Math.max(
      (span[0] + span[2] * direction.x) / camera.aspect,
      span[1] + span[2] * direction.y,
      2,
    ) *
      margin) /
      (2 * Math.tan((camera.fov * Math.PI) / 360)) +
    span[2] * 0.47;
  controls.maxDistance = Math.max(170, distance * 3);
  camera.far = controls.maxDistance * 2;
  camera.updateProjectionMatrix();
  controls.target.set(...center);
  controls.target.y += span[1] * 0.09;
  camera.position.copy(controls.target).addScaledVector(direction, distance);
  controls.update();
}

function lattice(
  group: THREE.Group,
  p: SceneNodePlacement,
  color: string,
  opacity: number,
  tensor: boolean,
  sample: number[],
  light: boolean,
) {
  const { width: w, height: h, depth: d } = p.size;
  const port = p.stageKind === 'input' || p.stageKind === 'output';
  const nx = tensor ? 9 : port ? 2 : p.stageKind === 'block' ? 10 : 4,
    ny = tensor ? 10 : 8,
    nz = tensor ? 7 : port ? 2 : 6;
  const segments: number[] = [];
  const line = (...v: number[]) => segments.push(...v);
  for (let i = 0; i <= nx; i++)
    for (let j = 0; j <= ny; j++) {
      const x = w * (i / nx - 0.5),
        y = h * (j / ny - 0.5);
      line(x, y, -d / 2, x, y, d / 2);
      if (i === 0)
        for (let k = 0; k <= nz; k++) {
          const z = d * (k / nz - 0.5);
          line(-w / 2, y, z, w / 2, y, z);
        }
      if (j === 0)
        for (let k = 0; k <= nz; k++) {
          const z = d * (k / nz - 0.5);
          line(x, -h / 2, z, x, h / 2, z);
        }
    }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(segments, 3));
  group.add(
    new THREE.LineSegments(
      geometry,
      new THREE.LineBasicMaterial({
        color: new THREE.Color(color).lerp(
          new THREE.Color(light ? '#f2fdff' : '#a8edff'),
          light ? 0.52 : 0.25,
        ),
        transparent: true,
        opacity: opacity * (light ? 0.5 : 0.35),
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }),
    ),
  );
  if (port) {
    const points = new THREE.BufferGeometry().setFromPoints(
      Array.from({ length: 5 }, (_, i) => new THREE.Vector3(0, (2 - i) * h * 0.18, d * 0.53)),
    );
    const colors =
      p.stageKind === 'output'
        ? ['#76ebff', '#ffbd69', '#af83ff', '#4fffd9', '#ff8ada']
        : Array(5).fill('#61ecff');
    points.setAttribute(
      'color',
      new THREE.Float32BufferAttribute(
        colors.flatMap((c) => new THREE.Color(c).toArray()),
        3,
      ),
    );
    group.add(
      new THREE.Points(
        points,
        new THREE.ShaderMaterial({
          vertexColors: true,
          transparent: true,
          depthWrite: false,
          vertexShader: `varying vec3 tint;void main(){tint=color;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);gl_PointSize=27.;}`,
          fragmentShader: `varying vec3 tint;void main(){float r=length(gl_PointCoord-.5);gl_FragColor=vec4(sqrt(tint)+.15*exp(-r*9.),1.-smoothstep(.19,.23,r)+.58*exp(-r*5.));}`,
        }),
      ),
    );
  } else {
    const cells = new THREE.InstancedMesh(
      new THREE.BoxGeometry((w / nx) * 0.94, (h / ny) * 0.94, (d / nz) * 0.94),
      new THREE.MeshBasicMaterial({
        transparent: true,
        opacity: opacity * (tensor ? 0.65 : light ? 0.44 : 0.32),
        depthWrite: false,
      }),
      nx * ny * nz,
    );
    const peak = Math.max(0.000001, ...sample.map(Math.abs));
    for (let i = 0; i < cells.count; i++) {
      const x = i % nx,
        y = Math.floor(i / nx) % ny,
        z = Math.floor(i / nx / ny);
      cells.setMatrixAt(
        i,
        new THREE.Matrix4().makeTranslation(
          ((x + 0.5) / nx - 0.5) * w,
          ((y + 0.5) / ny - 0.5) * h,
          ((z + 0.5) / nz - 0.5) * d,
        ),
      );
      const value = sample[i];
      cells.setColorAt(
        i,
        value !== undefined
          ? new THREE.Color(
              value < 0 ? (light ? '#da7a28' : '#ff9e54') : light ? '#10a68d' : '#72ffdf',
            ).multiplyScalar(
              light ? 0.55 + (0.45 * Math.abs(value)) / peak : 0.25 + Math.abs(value) / peak,
            )
          : new THREE.Color(color).multiplyScalar(
              light
                ? 0.47 + (0.34 * (y + 1)) / ny + 0.22 * (x % 3 === 0 ? 1 : 0)
                : 0.24 + (0.48 * (y + 1)) / ny + 0.36 * (x % 3 === 0 ? 1 : 0),
            ),
      );
    }
    group.add(cells);
  }
}

function addEdge(
  content: THREE.Group,
  source: THREE.Group,
  target: THREE.Group,
  edgeId: string,
  selected: boolean,
  diffStatus: DiffStatus = 'unchanged',
  light = false,
): void {
  const start = source.position.clone(),
    end = target.position.clone();
  const direction = end.clone().sub(start).normalize();
  const extent = (g: THREE.Group) => {
    const size = g.userData.size;
    return (
      Math.min(
        size.width / Math.abs(direction.x),
        size.height / Math.abs(direction.y),
        size.depth / Math.abs(direction.z),
      ) * 0.51
    );
  };
  start.addScaledVector(direction, extent(source));
  end.addScaledVector(direction, -extent(target));
  const curve = new THREE.CatmullRomCurve3([start, start.clone().lerp(end, 0.5), end]);
  const points = curve.getPoints(22);
  const lineGeometry = new THREE.BufferGeometry().setFromPoints(points);
  const diffColor =
    diffStatus === 'unchanged' ? null : new THREE.Color(DIFF_STATUS_COLOR[diffStatus]);
  const lineMaterial = new THREE.LineBasicMaterial({
    color: diffColor
      ? diffColor.getHex()
      : light
        ? selected
          ? 0x0b789b
          : 0x3a8caf
        : selected
          ? 0x8be9ff
          : 0xa8dbff,
    transparent: true,
    opacity: diffColor ? 0.96 : selected ? 1 : light ? 0.8 : 0.87,
    depthWrite: false,
  });
  const line = new THREE.Line(lineGeometry, lineMaterial);
  line.userData.edgeId = edgeId;
  line.userData.diffStatus = diffStatus;
  const routeColor = source.userData.routeColor ?? target.userData.routeColor;
  if (routeColor) lineMaterial.color.set(routeColor);
  content.add(line);
  if (content.userData.flow && selected) {
    const cloud = new THREE.BufferGeometry();
    cloud.setAttribute('position', new THREE.Float32BufferAttribute(new Float32Array(96 * 3), 3));
    const sparks = new THREE.Points(
      cloud,
      new THREE.PointsMaterial({
        color: light ? 0x147d9d : 0x67efff,
        size: 0.105,
        transparent: true,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }),
    );
    content.add(sparks);
    content.userData.flow.push((t: number) => {
      const a = cloud.attributes.position;
      for (let i = 0; i < a.count; i++) {
        const v = start.clone().lerp(end, (t + i * 0.618) % 1);
        a.setXYZ(
          i,
          v.x,
          v.y + 0.18 * Math.sin(i * 37 + t * 5),
          v.z + 0.18 * Math.cos(i * 23 + t * 4),
        );
      }
      a.needsUpdate = true;
    });
    sparks.frustumCulled = false;
  }

  const arrowGeometry = new THREE.ConeGeometry(0.16, 0.44, 8);
  const arrowMaterial = new THREE.MeshBasicMaterial({
    color: diffColor
      ? diffColor.getHex()
      : light
        ? selected
          ? 0x0c6687
          : 0x247c9f
        : selected
          ? 0xb5f5ff
          : 0x70b8ff,
    transparent: true,
    opacity: diffColor ? 0.96 : selected ? 1 : 0.72,
    depthWrite: false,
  });
  const arrow = new THREE.Mesh(arrowGeometry, arrowMaterial);
  arrow.position.copy(end).addScaledVector(direction, -0.22);
  arrow.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), direction);
  if (routeColor) arrowMaterial.color.set(routeColor);
  content.add(arrow);
}

function createLabel(
  placement: SceneNodePlacement,
  selected: boolean,
  color: string,
  onSelect: () => void,
  onToggle: () => void,
  showDimensions: boolean,
  showParams: boolean,
): HTMLButtonElement {
  const label = document.createElement('button');
  label.type = 'button';
  label.className = `scene3d-three__label${selected ? ' is-selected' : ''}`;
  label.classList.add(
    placement.node.kind === 'module'
      ? 'is-module'
      : placement.node.kind === 'io'
        ? 'is-io'
        : 'is-detail',
  );
  if (placement.node.parent_id === null) label.classList.add('is-root');
  label.dataset.nodeId = placement.node.id;
  const name = document.createElement('span');
  name.className = 'scene3d-three__label-name';
  name.textContent =
    placement.branchLabel ??
    placement.stageLabel ??
    placement.node.name.split('.').at(-1) ??
    placement.node.name;
  label.append(name);
  if (placement.stageDetail) {
    const detail = document.createElement('small');
    detail.className = 'scene3d-three__label-meta';
    detail.dataset.labelMeta =
      showDimensions && placement.stageDetail.startsWith('[') ? 'dimensions' : 'stage';
    detail.textContent = placement.stageDetail;
    label.append(detail);
  }
  if (showDimensions && !placement.stageDetail?.startsWith('[')) {
    const shape = placement.node.outputs[0]?.shape ?? placement.node.inputs[0]?.shape;
    const dimensions = document.createElement('small');
    dimensions.className = 'scene3d-three__label-meta';
    dimensions.dataset.labelMeta = 'dimensions';
    dimensions.textContent = shape ? formatShape(shape) : 'shape —';
    label.append(dimensions);
  }
  if (showParams) {
    const parameters = document.createElement('small');
    parameters.className = 'scene3d-three__label-meta';
    parameters.dataset.labelMeta = 'params';
    parameters.textContent = `${formatCompactNumber(
      placement.stageParamTotal ?? placement.node.parameters?.total ?? 0,
    )} 参数`;
    label.append(parameters);
  }
  label.title = placement.stageLabel
    ? `${placement.stageLabel} · ${placement.stageDetail ?? ''}${
        placement.node.kind === 'module' ? ' · 双击进入模块拆解' : ''
      }`
    : `${placement.node.name} · ${placement.node.op_type}`;
  label.setAttribute(
    'aria-label',
    placement.stageLabel ? `选择阶段 ${placement.stageLabel}` : `选择节点 ${placement.node.name}`,
  );
  label.style.setProperty('--node-color', color);
  if (placement.node.kind === 'module' && !placement.stageLabel) {
    label.title += ' · 双击展开 / 收起';
  }
  label.addEventListener('click', (event) => {
    event.stopPropagation();
    onSelect();
  });
  if (placement.node.kind === 'module') {
    label.addEventListener('dblclick', (event) => {
      event.stopPropagation();
      onToggle();
    });
  }
  return label;
}

function nodeGeometry(placement: SceneNodePlacement): THREE.BufferGeometry {
  return new THREE.BoxGeometry(placement.size.width, placement.size.height, placement.size.depth);
}

function nodeColor(node: ModelNode, overrides: Record<string, string>): string {
  return overrides[node.id] ?? categoryMeta(node.category).color;
}

function addExplodeCore(content: THREE.Group, layout: ModelSceneLayout, light: boolean): void {
  if (!layout.focus) return;
  const width = Math.max(2.4, layout.bounds.span[0] + 1.7);
  const height = Math.max(2.2, layout.bounds.span[1] + 1.8);
  const depth = Math.max(2.0, layout.bounds.span[2] + 1.6);
  const frame = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.BoxGeometry(width, height, depth)),
    new THREE.LineBasicMaterial({
      color: light ? 0x2c8cb8 : 0x66d9ff,
      transparent: true,
      opacity: light ? 0.62 : 0.4,
      depthWrite: false,
    }),
  );
  frame.position.set(layout.bounds.center[0], layout.bounds.center[1], layout.bounds.center[2]);
  content.add(frame);
  const caption = document.createElement('div');
  caption.className = 'scene3d-three__focus-label';
  caption.textContent = `拆解 · ${layout.focus.name}`;
  const label = new CSS2DObject(caption);
  label.position.set(
    layout.bounds.center[0],
    layout.bounds.center[1] + height / 2 + 0.3,
    layout.bounds.center[2],
  );
  content.add(label);
}

function addTensorAxes(content: THREE.Group, placement: SceneNodePlacement): void {
  const shape = placement.node.outputs[0]?.shape ?? placement.node.inputs[0]?.shape;
  if (!shape || shape.length === 0) return;
  const tail = shape.slice(-3).map((dimension) => String(dimension ?? '?'));
  const labels =
    tail.length >= 3
      ? [`序列 ${tail[1]}`, `特征 ${tail[2]}`, `批次 ${tail[0]}`]
      : tail.length === 2
        ? [`长度 ${tail[1]}`, `批次 ${tail[0]}`]
        : [`轴 ${tail[0]}`];
  const addAxis = (text: string, x: number, y: number, z: number, className: string) => {
    const element = document.createElement('span');
    element.className = `scene3d-three__axis-label ${className}`;
    element.textContent = text;
    const axis = new CSS2DObject(element);
    axis.position.set(x, y, z);
    content.add(axis);
  };
  const { width, height, depth } = placement.size;
  addAxis(labels[0], 0, -height / 2 - 0.62, depth / 2 + 0.3, 'is-x');
  if (labels[1]) addAxis(labels[1], -width / 2 - 0.9, 0, 0, 'is-y');
  if (labels[2]) addAxis(labels[2], width / 2 + 0.7, -height / 2 + 0.25, 0, 'is-z');
}

function formatTensorStat(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—';
  if (Math.abs(value) >= 1000 || (Math.abs(value) > 0 && Math.abs(value) < 0.001)) {
    return value.toExponential(2);
  }
  return Number(value.toFixed(3)).toString();
}

export function ThreeStructureScene({
  ir,
  playback,
  diff,
  showPlayback = true,
}: ThreeStructureSceneProps) {
  const selectedNodeId = useWorkspaceStore((state) => state.selectedNodeId);
  const expandedModules = useWorkspaceStore((state) => state.expandedModules);
  const light = useThemeStore((state) => state.theme) === 'light';
  const byId = useMemo(() => new Map(ir.nodes.map((node) => [node.id, node])), [ir]);
  const rootNodes = useMemo(() => orderedTopLevelNodes(ir), [ir]);

  const [panel, setPanel] = useState<ScenePanel>(null);
  const [sceneMode, setSceneMode] = useState<SceneMode>('architecture');
  const [showDimensions, setShowDimensions] = useState(false);
  const [showParams, setShowParams] = useState(false);
  const [hiddenRootIds, setHiddenRootIds] = useState<Set<string>>(() => new Set());
  const [layerSpacing, setLayerSpacing] = useState(DEFAULT_LAYER_SPACING);
  const [nodeOpacity, setNodeOpacity] = useState(0.56);
  const [showEdges, setShowEdges] = useState(true);
  const [colorOverrides, setColorOverrides] = useState<Record<string, string>>({});
  const [webglFailed, setWebglFailed] = useState(false);
  const [trace, setTrace] = useState<TraceRun | null>(null);
  const [traceLoading, setTraceLoading] = useState(false);
  const [traceError, setTraceError] = useState<string | null>(null);
  const [traceIndex, setTraceIndex] = useState(0);
  const [tracePlaying, setTracePlaying] = useState(false);

  const hostRef = useRef<HTMLDivElement>(null);
  const {
    ref: sceneRootRef,
    isFullscreen,
    toggleFullscreen,
  } = useFullscreenElement<HTMLDivElement>();
  const runtimeRef = useRef<ThreeRuntime | null>(null);
  const shouldFitRef = useRef(true);

  const baseLayout = useMemo(
    () =>
      layoutModelScene3D(ir, expandedModules, {
        layerSpacing,
        hiddenRootIds,
      }),
    [ir, expandedModules, layerSpacing, hiddenRootIds],
  );
  const architectureLayout = useMemo(
    () => layoutArchitectureScene(ir, { layerSpacing, hiddenRootIds }),
    [hiddenRootIds, ir, layerSpacing],
  );
  const branchExpandedModules = useMemo(
    () =>
      ir.nodes.length <= MAX_THREE_NODES
        ? Object.fromEntries(moduleIds(ir).map((id) => [id, true]))
        : expandedModules,
    [expandedModules, ir],
  );
  const branchLayout = useMemo(
    () =>
      sceneMode === 'branch'
        ? layoutBranchScene3D(ir, branchExpandedModules, { layerSpacing, hiddenRootIds })
        : null,
    [branchExpandedModules, hiddenRootIds, ir, layerSpacing, sceneMode],
  );
  const explodeTarget = useMemo(
    () => (sceneMode === 'explode' ? explodableModuleFor(ir, selectedNodeId ?? null) : null),
    [ir, sceneMode, selectedNodeId],
  );
  const explodeLayout = useMemo(
    () =>
      sceneMode === 'explode'
        ? layoutExplodedModule(ir, explodeTarget?.id ?? null, { layerSpacing })
        : null,
    [explodeTarget?.id, ir, layerSpacing, sceneMode],
  );
  const tensorLayout = useMemo(
    () =>
      sceneMode === 'tensor'
        ? layoutTensorFocusScene(ir, selectedNodeId ?? defaultSelectionId(ir), { layerSpacing })
        : null,
    [ir, layerSpacing, sceneMode, selectedNodeId],
  );
  const useStageBlocks = !diff && (sceneMode === 'architecture' || sceneMode === 'execution');
  const layout: ModelSceneLayout = useStageBlocks
    ? architectureLayout
    : sceneMode === 'explode'
      ? (explodeLayout ?? baseLayout)
      : sceneMode === 'tensor'
        ? (tensorLayout ?? baseLayout)
        : sceneMode === 'branch'
          ? (branchLayout ?? baseLayout)
          : baseLayout;

  const selectedNode = selectedNodeId ? byId.get(selectedNodeId) : undefined;
  const selectedTopRootId = useMemo(() => {
    let current = selectedNodeId ? byId.get(selectedNodeId) : undefined;
    while (current?.parent_id) current = byId.get(current.parent_id);
    return current?.id ?? null;
  }, [byId, selectedNodeId]);
  const visibleEdgeDiff = useMemo(
    () => (diff ? projectVisibleEdgeStatus(ir, expandedModules, diff) : null),
    [diff, expandedModules, ir],
  );
  const selectedColor = selectedNode
    ? nodeColor(selectedNode, colorOverrides)
    : categoryMeta('other').color;
  const expandedAncestor = useMemo(() => {
    if (!selectedNodeId) return null;
    const current = byId.get(selectedNodeId);
    if (!current) return null;
    if (current.kind === 'module' && expandedModules[current.id]) return current;
    let parentId = current.parent_id;
    while (parentId) {
      if (expandedModules[parentId]) return byId.get(parentId) ?? null;
      const parent = byId.get(parentId);
      parentId = parent?.parent_id ?? null;
    }
    return null;
  }, [byId, expandedModules, selectedNodeId]);
  const traceEvents = useMemo(
    () => (trace ? [...trace.events].sort((left, right) => left.sequence - right.sequence) : []),
    [trace],
  );
  const currentTraceEvent = sceneMode === 'execution' ? (traceEvents[traceIndex] ?? null) : null;
  const traceHighlightId = useMemo(() => {
    if (sceneMode !== 'execution' || !currentTraceEvent?.node_id) return null;
    if (!byId.has(currentTraceEvent.node_id)) return null;
    return visibleRepresentative(currentTraceEvent.node_id, byId, expandedModules);
  }, [byId, currentTraceEvent, expandedModules, sceneMode]);
  const traceStageRootId = useMemo(() => {
    const nodeId = currentTraceEvent?.node_id;
    if (sceneMode !== 'execution' || !nodeId) return null;
    let current = byId.get(nodeId);
    while (current?.parent_id) current = byId.get(current.parent_id);
    return current?.id ?? null;
  }, [byId, currentTraceEvent, sceneMode]);
  const selectedTensor = useMemo(() => {
    if (!selectedNode) return null;
    return (
      selectedNode.outputs.find((tensor) => tensor.role !== 'parameter') ??
      selectedNode.outputs[0] ??
      selectedNode.inputs.find((tensor) => tensor.role !== 'parameter') ??
      selectedNode.inputs[0] ??
      null
    );
  }, [selectedNode]);
  const selectedTraceObservation = useMemo<TraceTensor | null>(() => {
    if (!trace || !selectedNodeId) return null;
    for (let index = traceEvents.length - 1; index >= 0; index -= 1) {
      const event = traceEvents[index];
      if (event.node_id === selectedNodeId && event.outputs[0]) return event.outputs[0];
    }
    return null;
  }, [selectedNodeId, trace, traceEvents]);
  const traceSample = selectedTraceObservation?.stats?.sample ?? [];
  const traceSamplePeak = traceSample.reduce(
    (peak, value) => Math.max(peak, Math.abs(value)),
    1e-9,
  );

  useEffect(() => {
    if (sceneMode !== 'execution' && sceneMode !== 'tensor') return;
    let cancelled = false;
    async function loadLatestTrace() {
      setTraceLoading(true);
      setTraceError(null);
      setTraceIndex(0);
      setTracePlaying(false);
      try {
        const listing = await listModelTraces(ir.model_id);
        if (cancelled) return;
        if (listing.items.length === 0) {
          setTrace(null);
          return;
        }
        const latest = listing.items.find((item) => item.status === 'completed');
        if (!latest) {
          setTrace(null);
          return;
        }
        const loaded = await getModelTrace(ir.model_id, latest.id);
        if (cancelled) return;
        setTrace(loaded);
      } catch (caught) {
        if (!cancelled) setTraceError(toErrorMessage(caught));
      } finally {
        if (!cancelled) setTraceLoading(false);
      }
    }
    void loadLatestTrace();
    return () => {
      cancelled = true;
    };
  }, [ir.model_id, sceneMode]);

  useEffect(() => {
    if (sceneMode !== 'execution' || !tracePlaying || traceEvents.length < 2) return;
    if (traceIndex >= traceEvents.length - 1) {
      const timer = window.setTimeout(() => setTracePlaying(false), 0);
      return () => window.clearTimeout(timer);
    }
    const timer = window.setTimeout(() => {
      setTraceIndex((current) => Math.min(traceEvents.length - 1, current + 1));
    }, 720);
    return () => window.clearTimeout(timer);
  }, [sceneMode, traceEvents.length, traceIndex, tracePlaying]);

  useEffect(() => {
    if (sceneMode !== 'execution' || !currentTraceEvent?.node_id) return;
    if (byId.has(currentTraceEvent.node_id)) {
      useWorkspaceStore.getState().selectNode(currentTraceEvent.node_id);
    }
  }, [byId, currentTraceEvent, sceneMode]);

  // One WebGL scene/camera/controls instance lives for the life of this view.
  // It is created before the layout effect below so state changes can rebuild
  // node geometry without resetting a user's orbit camera.
  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;
    const probe = document.createElement('canvas');
    let hasWebGL: boolean;
    try {
      hasWebGL = Boolean(probe.getContext('webgl2') ?? probe.getContext('webgl'));
    } catch {
      hasWebGL = false;
    }
    if (!hasWebGL) {
      // Preflight avoids THREE logging a console error before our catch can
      // swap to the CSS/lucide fallback in WebGL-less environments.
      // eslint-disable-next-line react-hooks/set-state-in-effect
      setWebglFailed(true);
      return;
    }
    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: true,
        powerPreference: 'high-performance',
      });
    } catch {
      // Browsers without any WebGL context get the CSS/Lucide structure overview.
      setWebglFailed(true);
      return;
    }

    renderer.domElement.className = 'scene3d-three__canvas';
    renderer.domElement.setAttribute(
      'aria-label',
      'Three.js 3D 结构场景：拖动旋转，滚轮缩放，右键平移，点击节点选择',
    );
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setClearColor(light ? 0xf3f8fd : 0x06162c, 0);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    host.appendChild(renderer.domElement);

    const labelRenderer = new CSS2DRenderer();
    labelRenderer.domElement.className = 'scene3d-three__labels';
    host.appendChild(labelRenderer.domElement);

    const scene = new THREE.Scene();
    // Keep wide branch graphs readable even at long camera distances.
    scene.fog = null;
    const content = new THREE.Group();
    content.name = 'structure-content';
    scene.add(content);

    const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 1200);
    camera.position.set(0, 5, 14);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.09;
    controls.rotateSpeed = 0.72;
    controls.zoomSpeed = 0.9;
    controls.panSpeed = 0.7;
    controls.minDistance = 2.5;
    controls.maxDistance = 170;
    controls.target.set(0, 0, 0);

    scene.add(
      new THREE.HemisphereLight(
        light ? 0xffffff : 0x9ddcff,
        light ? 0xb8d0e0 : 0x081426,
        light ? 1.75 : 1.55,
      ),
    );
    const keyLight = new THREE.DirectionalLight(light ? 0xffffff : 0x9ad9ff, light ? 1.45 : 2.35);
    keyLight.position.set(10, 18, 14);
    scene.add(keyLight);
    const rimLight = new THREE.DirectionalLight(light ? 0xb7a8ff : 0x8c7cff, light ? 0.7 : 1.3);
    rimLight.position.set(-12, 5, -14);
    scene.add(rimLight);

    const starGeometry = new THREE.BufferGeometry();
    const starPositions = new Float32Array(150 * 3);
    let seed = 9137;
    const nextRandom = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 4294967296;
    };
    for (let index = 0; index < starPositions.length; index += 3) {
      starPositions[index] = (nextRandom() - 0.5) * 110;
      starPositions[index + 1] = (nextRandom() - 0.5) * 48;
      starPositions[index + 2] = (nextRandom() - 0.5) * 74;
    }
    starGeometry.setAttribute('position', new THREE.BufferAttribute(starPositions, 3));
    const points = new THREE.Points(
      starGeometry,
      new THREE.PointsMaterial({
        color: light ? 0x86b6d2 : 0x4f9ee9,
        size: 0.055,
        transparent: true,
        opacity: light ? 0.22 : 0.5,
        depthWrite: false,
      }),
    );
    scene.add(points);

    const runtime: ThreeRuntime = {
      renderer,
      labelRenderer,
      scene,
      camera,
      controls,
      content,
      raycaster: new THREE.Raycaster(),
      pointer: new THREE.Vector2(),
      layout: null,
      labelByNode: new Map(),
      hoveredNodeId: null,
    };
    runtimeRef.current = runtime;
    shouldFitRef.current = true;

    const resize = () => {
      const width = host.clientWidth;
      const height = host.clientHeight;
      if (width < 2 || height < 2) return;
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      renderer.setSize(width, height, false);
      labelRenderer.setSize(width, height);
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
      if (runtime.layout) fitCamera(runtime, runtime.layout);
    };
    const resizeObserver = new ResizeObserver(resize);
    resizeObserver.observe(host);
    resize();

    const pointerFromEvent = (event: MouseEvent) => {
      const rect = renderer.domElement.getBoundingClientRect();
      runtime.pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
      runtime.pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
      runtime.raycaster.setFromCamera(runtime.pointer, camera);
    };
    const pickNode = (event: MouseEvent): ModelNode | null => {
      pointerFromEvent(event);
      const intersections = runtime.raycaster.intersectObjects(runtime.content.children, true);
      for (const hit of intersections) {
        let object: THREE.Object3D | null = hit.object;
        while (object) {
          const nodeId = object.userData.nodeId as string | undefined;
          if (nodeId) return byId.get(nodeId) ?? null;
          object = object.parent;
        }
      }
      return null;
    };
    const toggleNode = (node: ModelNode) => {
      const store = useWorkspaceStore.getState();
      store.selectNode(node.id);
      if (node.kind === 'module') {
        shouldFitRef.current = true;
        store.toggleModule(node.id);
      }
    };
    let pointerDown: { x: number; y: number } | null = null;
    const onPointerDown = (event: PointerEvent) => {
      if (event.button === 0) pointerDown = { x: event.clientX, y: event.clientY };
    };
    const onClick = (event: MouseEvent) => {
      if (
        pointerDown &&
        Math.hypot(event.clientX - pointerDown.x, event.clientY - pointerDown.y) > 5
      ) {
        pointerDown = null;
        return;
      }
      pointerDown = null;
      const node = pickNode(event);
      if (node) useWorkspaceStore.getState().selectNode(node.id);
      else useWorkspaceStore.getState().selectNode(null);
    };
    const onDoubleClick = (event: MouseEvent) => {
      const node = pickNode(event);
      if (
        node?.kind === 'module' &&
        runtime.layout?.nodes.some((p) => p.stageRootIds?.includes(node.id))
      ) {
        useWorkspaceStore.getState().selectNode(node.id);
        setSceneMode('explode');
      } else if (node) toggleNode(node);
    };
    const setHover = (nodeId: string | null) => {
      if (runtime.hoveredNodeId === nodeId) return;
      if (runtime.hoveredNodeId) {
        runtime.labelByNode.get(runtime.hoveredNodeId)?.classList.remove('is-hovered');
      }
      runtime.hoveredNodeId = nodeId;
      if (nodeId) runtime.labelByNode.get(nodeId)?.classList.add('is-hovered');
      renderer.domElement.style.cursor = nodeId ? 'pointer' : 'grab';
    };
    const onPointerMove = (event: PointerEvent) => {
      if (pointerDown) return;
      setHover(pickNode(event)?.id ?? null);
    };
    const onPointerLeave = () => setHover(null);
    renderer.domElement.addEventListener('pointerdown', onPointerDown);
    renderer.domElement.addEventListener('click', onClick);
    renderer.domElement.addEventListener('dblclick', onDoubleClick);
    renderer.domElement.addEventListener('pointermove', onPointerMove);
    renderer.domElement.addEventListener('pointerleave', onPointerLeave);

    let frame = 0;
    const draw = () => {
      controls.update();
      if (runtime.content.userData.playing)
        runtime.content.userData.time = (runtime.content.userData.time ?? 0) + 0.012;
      for (const update of runtime.content.userData.flow ?? [])
        update(runtime.content.userData.time ?? 0);
      renderer.render(scene, camera);
      labelRenderer.render(scene, camera);
      frame = window.requestAnimationFrame(draw);
    };
    frame = window.requestAnimationFrame(draw);

    return () => {
      window.cancelAnimationFrame(frame);
      resizeObserver.disconnect();
      renderer.domElement.removeEventListener('pointerdown', onPointerDown);
      renderer.domElement.removeEventListener('click', onClick);
      renderer.domElement.removeEventListener('dblclick', onDoubleClick);
      renderer.domElement.removeEventListener('pointermove', onPointerMove);
      renderer.domElement.removeEventListener('pointerleave', onPointerLeave);
      controls.dispose();
      disposeObjectTree(scene);
      renderer.dispose();
      renderer.domElement.remove();
      labelRenderer.domElement.remove();
      runtimeRef.current = null;
    };
  }, [byId, ir, light]);

  useEffect(() => {
    // Outline/tree expansion and layer-spacing changes also change the layout;
    // refit for those changes, while selection/style changes keep the camera.
    shouldFitRef.current = true;
  }, [layout]);

  // Rebuild the model group whenever visibility/selection/styling changes.
  // The camera + orbit controls stay untouched so the user keeps their view.
  useEffect(() => {
    const runtime = runtimeRef.current;
    if (!runtime) return;
    runtime.scene.remove(runtime.content);
    disposeObjectTree(runtime.content);
    const content = new THREE.Group();
    content.name = 'structure-content';
    runtime.content = content;
    runtime.scene.add(content);
    runtime.layout = layout;
    if (sceneMode === 'execution' && currentTraceEvent) {
      content.userData.flow = [];
      content.userData.playing = tracePlaying;
    }

    if (layout.nodes.length > MAX_THREE_NODES) {
      if (shouldFitRef.current) {
        fitCamera(runtime, layout);
        shouldFitRef.current = false;
      }
      return;
    }

    const nodeGroups = new Map<string, THREE.Group>();
    const labelByNode = new Map<string, HTMLButtonElement>();
    runtime.hoveredNodeId = null;
    const hotNodeIds = new Set<string>();
    const branchPointIds = new Set<string>();
    if (sceneMode === 'branch') {
      const outDegree = new Map<string, number>();
      for (const edge of layout.edges) {
        outDegree.set(edge.source, (outDegree.get(edge.source) ?? 0) + 1);
      }
      for (const [nodeId, degree] of outDegree) {
        if (degree > 1) branchPointIds.add(nodeId);
      }
    }
    for (const placement of layout.nodes) {
      const { node, position, size } = placement;
      const diffStatus = diff?.nodeStatus[node.id] ?? 'unchanged';
      const color =
        diffStatus === 'unchanged'
          ? (colorOverrides[node.id] ??
            placement.branchColor ??
            (sceneMode === 'tensor'
              ? '#209dff'
              : placement.stageKind
                ? placement.stageKind === 'head' || /decoder/i.test(node.name)
                  ? '#9954ff'
                  : placement.stageKind === 'block'
                    ? '#297fff'
                    : '#17bfff'
                : nodeColor(node, colorOverrides)))
          : DIFF_STATUS_COLOR[diffStatus];
      const colorValue = new THREE.Color(color);
      const stageBlock = Boolean(placement.stageRootIds);
      const stageRootIds = placement.stageRootIds;
      const selected = stageRootIds
        ? selectedTopRootId !== null && stageRootIds.includes(selectedTopRootId)
        : node.id === selectedNodeId;
      const traceActive = stageRootIds
        ? traceStageRootId !== null && stageRootIds.includes(traceStageRootId)
        : node.id === traceHighlightId;
      const highlighted = selected || traceActive;
      if (highlighted) hotNodeIds.add(node.id);
      const group = new THREE.Group();
      group.name = `node:${node.id}`;
      group.userData.nodeId = node.id;
      group.userData.size = size;
      group.position.set(position[0], position[1], position[2]);

      const geometry = nodeGeometry(placement);
      const emissiveBase = highlighted
        ? traceActive && !selected
          ? 0.68
          : 0.48
        : diffStatus === 'unchanged'
          ? stageBlock
            ? 0.22
            : 0.12
          : 0.34;
      const material = new THREE.MeshStandardMaterial({
        color: colorValue.clone().multiplyScalar(light ? 0.82 : 0.58),
        emissive: colorValue,
        emissiveIntensity: light ? emissiveBase * 0.55 : emissiveBase,
        metalness: light ? 0.12 : 0.3,
        roughness: light ? 0.46 : 0.34,
        transparent: true,
        opacity: Math.min(
          1,
          (highlighted ? nodeOpacity + 0.22 : stageBlock ? nodeOpacity + 0.1 : nodeOpacity) +
            (light ? 0.16 : 0),
        ),
        depthWrite: nodeOpacity > 0.72,
      });
      const mesh = new THREE.Mesh(geometry, material);
      mesh.userData.nodeId = node.id;
      if (stageBlock || sceneMode === 'tensor') {
        material.opacity = light
          ? Math.min(0.62, nodeOpacity * (highlighted ? 0.72 : 0.48))
          : nodeOpacity * 0.33;
        material.depthWrite = false;
        if (layout.nodes.length <= 48)
          lattice(
            group,
            placement,
            color,
            nodeOpacity,
            sceneMode === 'tensor',
            sceneMode === 'tensor' ? (selectedTraceObservation?.stats?.sample ?? []) : [],
            light,
          );
      } else mesh.scale.setScalar(highlighted ? 1.055 : 1);
      group.add(mesh);

      const edgeGeometry = new THREE.EdgesGeometry(geometry);
      const edgeMaterial = new THREE.LineBasicMaterial({
        color: colorValue
          .clone()
          .lerp(
            new THREE.Color(light ? 0x0d3a57 : 0xffffff),
            light ? (selected ? 0.08 : 0.18) : selected ? 0.5 : 0.24,
          ),
        transparent: true,
        opacity: highlighted ? 1 : 0.62,
        depthWrite: false,
      });
      group.add(new THREE.LineSegments(edgeGeometry, edgeMaterial));

      if (placement.stageStackCount && placement.stageStackCount > 1) {
        const sliceMaterial = new THREE.LineBasicMaterial({
          color: colorValue
            .clone()
            .lerp(new THREE.Color(light ? 0x0d3a57 : 0xffffff), light ? 0.14 : 0.35),
          transparent: true,
          opacity: 0.3,
          depthWrite: false,
        });
        for (let slice = 1; slice < placement.stageStackCount; slice += 1) {
          const x = -size.width / 2 + (slice * size.width) / placement.stageStackCount;
          const y = size.height / 2;
          const d = size.depth / 2;
          const loop = new THREE.Line(
            new THREE.BufferGeometry().setFromPoints([
              new THREE.Vector3(x, y, -d),
              new THREE.Vector3(x, y, d),
              new THREE.Vector3(x, -y, d),
              new THREE.Vector3(x, -y, -d),
              new THREE.Vector3(x, y, -d),
            ]),
            sliceMaterial,
          );
          group.add(loop);
        }
      }

      if (highlighted) {
        const haloGeometry = new THREE.EdgesGeometry(geometry);
        const halo = new THREE.LineSegments(
          haloGeometry,
          new THREE.LineBasicMaterial({
            color:
              traceActive && !selected
                ? light
                  ? 0xa8710a
                  : 0xffd166
                : light
                  ? 0x167b9f
                  : 0xbaf3ff,
            transparent: true,
            opacity: 0.95,
            depthWrite: false,
          }),
        );
        halo.scale.setScalar(1.075);
        group.add(halo);
      }

      const labelElement = createLabel(
        placement,
        selected,
        color,
        () => useWorkspaceStore.getState().selectNode(node.id),
        () => {
          useWorkspaceStore.getState().selectNode(node.id);
          if (stageRootIds && sceneMode === 'architecture' && node.kind === 'module') {
            shouldFitRef.current = true;
            setPanel(null);
            setTracePlaying(false);
            setSceneMode('explode');
          } else {
            shouldFitRef.current = true;
            useWorkspaceStore.getState().toggleModule(node.id);
          }
        },
        showDimensions,
        showParams,
      );
      const label = new CSS2DObject(labelElement);
      label.position.set(
        0,
        stageBlock
          ? size.height / 2 + size.depth * 0.18 + 1.35
          : sceneMode === 'tensor'
            ? size.height / 2 + 1.1
            : 0,
        0,
      );
      group.add(label);
      if (diffStatus !== 'unchanged') {
        labelElement.classList.add(`is-diff-${diffStatus}`);
        labelElement.dataset.diffStatus = diffStatus;
        labelElement.title = `${labelElement.title} · ${diffStatus}`;
      }
      if (traceActive) labelElement.classList.add('is-trace-active');
      if (branchPointIds.has(node.id)) labelElement.classList.add('is-branch-point');
      if (placement.branchLabel) {
        labelElement.classList.add('is-route');
        group.userData.routeColor = placement.layer === 1 ? color : null;
      }
      if (stageRootIds) labelElement.classList.add('is-stage');
      content.add(group);
      nodeGroups.set(node.id, group);
      labelByNode.set(node.id, labelElement);
    }
    runtime.labelByNode = labelByNode;

    if (sceneMode === 'explode' && layout.focus) addExplodeCore(content, layout, light);
    if (sceneMode === 'tensor' && layout.nodes.length === 1) {
      addTensorAxes(content, layout.nodes[0]);
    }

    if (showEdges) {
      for (const edge of layout.edges) {
        const source = nodeGroups.get(edge.source);
        const target = nodeGroups.get(edge.target);
        if (!source || !target) continue;
        addEdge(
          content,
          source,
          target,
          edge.id,
          hotNodeIds.has(edge.source) || hotNodeIds.has(edge.target),
          visibleEdgeDiff?.[edge.id] ?? 'unchanged',
          light,
        );
      }
    }

    if (shouldFitRef.current) {
      fitCamera(runtime, layout);
      shouldFitRef.current = false;
    }
  }, [
    colorOverrides,
    diff,
    layout,
    nodeOpacity,
    selectedNodeId,
    showDimensions,
    showEdges,
    showParams,
    sceneMode,
    selectedTopRootId,
    traceStageRootId,
    currentTraceEvent,
    tracePlaying,
    selectedTraceObservation,
    traceHighlightId,
    visibleEdgeDiff,
    light,
  ]);

  if (webglFailed) {
    return <CssStructureScene3D ir={ir} playback={playback} />;
  }

  const tooManyNodes = layout.nodes.length > MAX_THREE_NODES;
  const tooManyRoots = rootNodes.length > 80;
  const activeMode = SCENE_MODES.find((mode) => mode.id === sceneMode) ?? SCENE_MODES[0];
  const architectureInternalCount = layout.nodes.reduce(
    (total, placement) => total + (placement.stageNodeCount ?? 0),
    0,
  );
  const modeSummary =
    sceneMode === 'architecture'
      ? useStageBlocks
        ? `${layout.nodes.length} 阶段 · ${architectureInternalCount} 内部节点 · ${layout.depthCount} 层结构`
        : `${layout.nodes.length} 节点 · ${layout.layerCount} 执行级 · ${layout.depthCount} 深度层`
      : sceneMode === 'explode'
        ? layout.focus
          ? `${layout.focus.name} · ${layout.focus.childCount} 个子节点 · ${layout.edges.length} 条内部边`
          : '没有可拆解的模块'
        : sceneMode === 'tensor'
          ? `${selectedTensor?.dtype ?? '—'} · ${formatShape(selectedTensor?.shape ?? null)} · ${selectedTraceObservation?.stats ? '实测激活' : '静态形状'}`
          : sceneMode === 'branch'
            ? layout.nodes[0]?.branchLabel
              ? `MoE · ${layout.branchLaneCount} 个专家 · 路由结构示意`
              : `${layout.nodes.length} 节点 · ${layout.branchPointCount ?? 0} 分支点 · ${layout.branchLaneCount ?? 0} 条分支带`
            : traceLoading
              ? '正在读取最新 Trace…'
              : currentTraceEvent
                ? `${traceIndex + 1} / ${traceEvents.length} · ${currentTraceEvent.module_class || 'trace step'}`
                : '暂无真实 Trace';

  function chooseSceneMode(nextMode: SceneMode) {
    shouldFitRef.current = true;
    setSceneMode(nextMode);
    setPanel(null);
    setTracePlaying(false);
    if (nextMode === 'tensor' && !selectedNodeId) {
      const fallbackId = defaultSelectionId(ir);
      if (fallbackId) useWorkspaceStore.getState().selectNode(fallbackId);
    }
  }

  function showOverallLayout() {
    useWorkspaceStore.getState().collapseAll();
    useWorkspaceStore.getState().selectNode(null);
    setSceneMode('architecture');
    setPanel(null);
    setTracePlaying(false);
    shouldFitRef.current = true;
  }

  function expandAllModules() {
    useWorkspaceStore.getState().expandAll(moduleIds(ir));
    shouldFitRef.current = true;
  }

  function collapseAllModules() {
    useWorkspaceStore.getState().collapseAll();
    shouldFitRef.current = true;
  }

  function toggleHiddenRoot(rootId: string) {
    shouldFitRef.current = true;
    setHiddenRootIds((current) => {
      const next = new Set(current);
      if (next.has(rootId)) next.delete(rootId);
      else next.add(rootId);
      return next;
    });
  }

  function collapseExpandedAncestor() {
    if (!expandedAncestor) return;
    shouldFitRef.current = true;
    useWorkspaceStore.getState().setModuleExpanded(expandedAncestor.id, false);
    useWorkspaceStore.getState().selectNode(expandedAncestor.id);
  }

  function resetView() {
    if (runtimeRef.current?.layout) fitCamera(runtimeRef.current, runtimeRef.current.layout);
  }

  function openFullscreen() {
    void toggleFullscreen();
  }

  return (
    <div
      className={`scene3d scene3d--three${isFullscreen ? ' is-fullscreen' : ''}${layout.nodes.length > 12 ? ' scene3d--label-quiet' : ''}${useStageBlocks && layout.nodes.length > 5 ? ' scene3d--dense-stages' : ''}`}
      ref={sceneRootRef}
      data-layout-nodes={layout.nodes.length}
      data-layout-layers={layout.layerCount}
      data-depth-count={layout.depthCount}
      data-stage-count={useStageBlocks ? layout.nodes.length : layout.stages.length}
      data-scene-mode={sceneMode}
      data-branch-points={layout.branchPointCount ?? 0}
      data-branch-lanes={layout.branchLaneCount ?? 0}
      data-visible-tensor-count={layout.visibleTensorCount ?? 0}
      data-explode-child-count={layout.focus?.childCount ?? 0}
      data-trace-index={trace ? traceIndex : ''}
      data-trace-total={traceEvents.length}
      data-layer-spacing={layerSpacing.toFixed(2)}
      data-hidden-roots={hiddenRootIds.size}
      data-node-opacity={nodeOpacity.toFixed(2)}
      data-show-edges={showEdges ? '1' : '0'}
      data-show-dimensions={showDimensions ? '1' : '0'}
      data-diff-enabled={diff ? 'true' : 'false'}
    >
      <div className="scene3d-three__modebar" role="toolbar" aria-label="3D 视图控制栏">
        <div className="scene3d-three__mode-tabs" role="tablist" aria-label="3D 视图模式">
          {SCENE_MODES.map((mode) => (
            <button
              key={mode.id}
              type="button"
              role="tab"
              aria-selected={sceneMode === mode.id}
              className={sceneMode === mode.id ? 'is-active' : ''}
              title={mode.hint}
              data-scene-mode-tab={mode.id}
              onClick={() => chooseSceneMode(mode.id)}
            >
              {mode.label}
            </button>
          ))}
        </div>
        <div className="scene3d-three__mode-actions" aria-label="3D 视图操作">
          <button type="button" onClick={showOverallLayout} title="折叠到顶层整体并重新适配">
            整体布局
          </button>
          <button type="button" onClick={expandAllModules}>
            展开全部
          </button>
          <button type="button" onClick={collapseAllModules}>
            折叠全部
          </button>
          <button
            type="button"
            aria-pressed={!showEdges}
            onClick={() => setShowEdges((visible) => !visible)}
          >
            {showEdges ? '隐藏连接' : '显示连接'}
          </button>
          <button
            type="button"
            aria-pressed={showDimensions}
            onClick={() => setShowDimensions((visible) => !visible)}
          >
            显示维度
          </button>
          <button
            type="button"
            aria-pressed={showParams}
            onClick={() => setShowParams((visible) => !visible)}
          >
            显示参数
          </button>
          <button type="button" onClick={resetView} title="重置相机">
            重置视角
          </button>
        </div>
      </div>

      <div className="scene3d-three__body">
        <div className="scene3d-three__viewport" ref={hostRef} />

        <div className="scene3d-three__hud">
          <span className="scene3d-three__eyebrow">
            THREE.JS · {activeMode.label.toUpperCase()} · {sceneMode.toUpperCase()}
          </span>
          <strong>{modeSummary}</strong>
          <span>{activeMode.hint} · 拖动旋转 / 滚轮缩放 / 右键平移</span>
          {!useStageBlocks && sceneMode === 'architecture' && expandedAncestor && (
            <button
              type="button"
              className="scene3d-three__up"
              onClick={collapseExpandedAncestor}
              aria-label={`返回上层，收起 ${expandedAncestor.name}`}
            >
              ↑ 返回上层 · {expandedAncestor.name}
            </button>
          )}
          {sceneMode !== 'architecture' && (
            <button
              type="button"
              className="scene3d-three__up"
              onClick={() => chooseSceneMode('architecture')}
            >
              ← 返回分层架构
            </button>
          )}
        </div>

        {sceneMode === 'tensor' && (
          <aside
            className="scene3d-tensor-card"
            aria-label="Tensor 详情"
            data-tensor-node={selectedNodeId ?? ''}
            data-has-trace-stats={selectedTraceObservation?.stats ? 'true' : 'false'}
          >
            <span className="scene3d-tensor-card__eyebrow">
              TENSOR FIELD · {selectedTensor?.dtype ?? '—'}
            </span>
            {selectedTensor ? (
              <>
                <strong>{selectedNode?.name}</strong>
                <code>{formatShape(selectedTensor.shape)}</code>
                <span className="scene3d-tensor-card__axes">
                  X 序列 · Y 特征 · Z 批维 · 对数缩放
                </span>
                {selectedTraceObservation?.stats ? (
                  <>
                    <dl>
                      <div>
                        <dt>mean</dt>
                        <dd>{formatTensorStat(selectedTraceObservation.stats.mean)}</dd>
                      </div>
                      <div>
                        <dt>std</dt>
                        <dd>{formatTensorStat(selectedTraceObservation.stats.std)}</dd>
                      </div>
                      <div>
                        <dt>min</dt>
                        <dd>{formatTensorStat(selectedTraceObservation.stats.min)}</dd>
                      </div>
                      <div>
                        <dt>max</dt>
                        <dd>{formatTensorStat(selectedTraceObservation.stats.max)}</dd>
                      </div>
                    </dl>
                    {traceSample.length > 0 && (
                      <div className="scene3d-tensor-card__heatmap" aria-label="真实样本值色块">
                        <span>真实样本切片 · {traceSample.length} values</span>
                        <div>
                          {traceSample.slice(0, 64).map((value, index) => {
                            const strength = Math.min(1, Math.abs(value) / traceSamplePeak);
                            return (
                              <i
                                key={`${index}-${value}`}
                                title={`sample[${index}] = ${value}`}
                                style={{
                                  background:
                                    value >= 0
                                      ? `rgba(52, 202, 255, ${0.14 + strength * 0.76})`
                                      : `rgba(255, 167, 80, ${0.14 + strength * 0.76})`,
                                }}
                              />
                            );
                          })}
                        </div>
                      </div>
                    )}
                  </>
                ) : (
                  <small>
                    {ir.framework !== 'pytorch'
                      ? 'ONNX 不支持 Forward Trace；这里显示静态 shape 与 dtype。'
                      : trace
                        ? '这个节点没有对应的激活统计；可切换 Trace 步骤或查看计算分析。'
                        : '运行一次 Trace 后可查看真实激活均值 / 方差 / 范围。'}
                  </small>
                )}
              </>
            ) : (
              <small>选择节点后查看它的输入 / 输出 Tensor 与 Dtype。</small>
            )}
          </aside>
        )}

        <div className="scene3d__toolbar scene3d-three__toolbar" aria-label="3D 结构工具">
          <button
            type="button"
            className={panel === 'layers' ? 'is-active' : ''}
            aria-label="打开 3D 图层显示"
            aria-pressed={panel === 'layers'}
            title="按图层显示或隐藏"
            onClick={() => setPanel((current) => (current === 'layers' ? null : 'layers'))}
          >
            <Layers size={17} />
          </button>
          <button
            type="button"
            className={panel === 'appearance' ? 'is-active' : ''}
            aria-label="打开 3D 外观设置"
            aria-pressed={panel === 'appearance'}
            title="层间距 / 透明度 / 颜色"
            onClick={() => setPanel((current) => (current === 'appearance' ? null : 'appearance'))}
          >
            <SlidersHorizontal size={17} />
          </button>
          <button
            type="button"
            aria-label={isFullscreen ? '退出 3D 全屏' : '全屏查看 3D 结构'}
            aria-pressed={isFullscreen}
            title={isFullscreen ? '退出全屏（Esc）' : '全屏查看 3D 结构'}
            onClick={openFullscreen}
          >
            {isFullscreen ? <Minimize2 size={17} /> : <Maximize2 size={17} />}
          </button>
        </div>

        {panel === 'layers' && (
          <div className="scene3d-three__panel" role="dialog" aria-label="3D 图层显示">
            <header>
              <span>图层显示 · {hiddenRootIds.size} 已隐藏</span>
              <button type="button" aria-label="关闭 3D 图层显示" onClick={() => setPanel(null)}>
                <X size={14} />
              </button>
            </header>
            <div className="scene3d-three__layer-list">
              {rootNodes.slice(0, 80).map((node) => (
                <label key={node.id}>
                  <input
                    type="checkbox"
                    aria-label={`显示图层 ${node.name}`}
                    checked={!hiddenRootIds.has(node.id)}
                    onChange={() => toggleHiddenRoot(node.id)}
                  />
                  <span>{node.name}</span>
                  <small>
                    {node.kind === 'io'
                      ? node.io_role === 'input'
                        ? '输入'
                        : '输出'
                      : node.op_type}
                  </small>
                </label>
              ))}
            </div>
            {tooManyRoots && <p>仅列出前 80 个顶层图层，其余请使用 2D 结构图。</p>}
            <footer>
              <button
                type="button"
                onClick={() => {
                  shouldFitRef.current = true;
                  setHiddenRootIds(new Set());
                }}
                disabled={hiddenRootIds.size === 0}
              >
                <Check size={12} /> 显示全部图层
              </button>
            </footer>
          </div>
        )}

        {panel === 'appearance' && (
          <div className="scene3d-three__panel" role="dialog" aria-label="3D 外观设置">
            <header>
              <span>3D 外观与布局</span>
              <button type="button" aria-label="关闭 3D 外观设置" onClick={() => setPanel(null)}>
                <X size={14} />
              </button>
            </header>
            <div className="scene3d-three__field">
              <label htmlFor="three-layer-spacing">
                <span>层间距</span>
                <small>{layerSpacing.toFixed(1)}</small>
              </label>
              <input
                id="three-layer-spacing"
                aria-label="层间距"
                type="range"
                min={MIN_LAYER_SPACING}
                max={MAX_LAYER_SPACING}
                step={0.1}
                value={layerSpacing}
                onChange={(event) => {
                  shouldFitRef.current = true;
                  setLayerSpacing(Number(event.target.value));
                }}
              />
            </div>
            <div className="scene3d-three__field">
              <label htmlFor="three-node-opacity">
                <span>节点透明度</span>
                <small>{Math.round(nodeOpacity * 100)}%</small>
              </label>
              <input
                id="three-node-opacity"
                aria-label="节点透明度"
                type="range"
                min={0.2}
                max={1}
                step={0.02}
                value={nodeOpacity}
                onChange={(event) => setNodeOpacity(Number(event.target.value))}
              />
            </div>
            <label className="scene3d-three__check">
              <input
                type="checkbox"
                checked={showEdges}
                onChange={(event) => setShowEdges(event.target.checked)}
              />
              <span>显示有向连接线</span>
            </label>
            <div className="scene3d-three__color">
              <label htmlFor="three-node-color">
                <span>选中节点颜色</span>
                <small>{selectedNode ? selectedNode.name : '未选中节点'}</small>
              </label>
              <input
                id="three-node-color"
                type="color"
                aria-label="选中节点颜色"
                value={selectedColor}
                disabled={!selectedNode}
                onChange={(event) => {
                  if (!selectedNode) return;
                  setColorOverrides((current) => ({
                    ...current,
                    [selectedNode.id]: event.target.value,
                  }));
                }}
              />
            </div>
            <footer>
              <button
                type="button"
                onClick={() => setColorOverrides({})}
                disabled={Object.keys(colorOverrides).length === 0}
              >
                恢复分类配色
              </button>
              <button
                type="button"
                onClick={() => {
                  setLayerSpacing(DEFAULT_LAYER_SPACING);
                  setNodeOpacity(0.56);
                  setShowEdges(true);
                  setColorOverrides({});
                  shouldFitRef.current = true;
                }}
              >
                重置外观
              </button>
            </footer>
          </div>
        )}

        {tooManyNodes && (
          <div className="scene3d-three__notice" role="status">
            当前可见 {layout.nodes.length} 个节点，超过 3D 场景的 {MAX_THREE_NODES} 节点上限。
            请折叠模块或切换 2D 结构图。
          </div>
        )}
        {!tooManyNodes && layout.nodes.length === 0 && (
          <div className="scene3d-three__notice" role="status">
            已隐藏全部图层。
            <button type="button" onClick={() => setHiddenRootIds(new Set())}>
              显示全部图层
            </button>
          </div>
        )}
        {sceneMode === 'explode' && !layout.focus && (
          <div className="scene3d-three__notice" role="status">
            当前模型没有可拆解的子模块。请切回「分层架构」或先导入带嵌套模块的模型。
          </div>
        )}
      </div>

      {sceneMode === 'execution' ? (
        <div className="scene3d-tracebar" role="group" aria-label="3D 动态计算">
          {traceLoading ? (
            <div className="scene3d-tracebar__message">正在读取最新 Trace…</div>
          ) : traceError ? (
            <div className="scene3d-tracebar__message is-error" role="alert">
              读取 Trace 失败：{traceError}
            </div>
          ) : !trace || traceEvents.length === 0 ? (
            <div className="scene3d-tracebar__message">
              {ir.framework === 'pytorch'
                ? '还没有真实 Trace。请到「动态演示」运行一次前向。'
                : ir.format === 'architecture'
                  ? '配置推导图未加载权重，不能执行真实前向；动态计算需要可执行的 PyTorch 模型。'
                  : 'ONNX 仅支持静态结构，动态计算需要 PyTorch Trace。'}
            </div>
          ) : (
            <>
              <div className="scene3d-tracebar__controls">
                <button
                  type="button"
                  aria-label="上一步 Trace"
                  title="上一步 Trace"
                  disabled={traceIndex === 0}
                  onClick={() => {
                    setTracePlaying(false);
                    setTraceIndex((current) => Math.max(0, current - 1));
                  }}
                >
                  <ChevronLeft size={16} />
                </button>
                <button
                  type="button"
                  className="scene3d-tracebar__play"
                  aria-label={tracePlaying ? '暂停 Trace' : '播放 Trace'}
                  title={tracePlaying ? '暂停' : '逐步播放真实执行'}
                  disabled={traceEvents.length < 2}
                  onClick={() => {
                    if (traceIndex === traceEvents.length - 1) setTraceIndex(0);
                    setTracePlaying((playing) => !playing);
                  }}
                >
                  {tracePlaying ? <Pause size={15} /> : <Play size={15} />}
                </button>
                <input
                  className="scene3d__range"
                  type="range"
                  min={0}
                  max={Math.max(0, traceEvents.length - 1)}
                  step={1}
                  value={traceIndex}
                  aria-label="Trace 执行步骤"
                  onChange={(event) => {
                    setTracePlaying(false);
                    setTraceIndex(Number(event.target.value));
                  }}
                />
                <span className="scene3d-tracebar__count">
                  {traceIndex + 1} / {traceEvents.length}
                </span>
                <button
                  type="button"
                  aria-label="下一步 Trace"
                  title="下一步 Trace"
                  disabled={traceIndex >= traceEvents.length - 1}
                  onClick={() => {
                    setTracePlaying(false);
                    setTraceIndex((current) => Math.min(traceEvents.length - 1, current + 1));
                  }}
                >
                  <ChevronRight size={16} />
                </button>
              </div>
              {currentTraceEvent && (
                <div className="scene3d-tracebar__event">
                  <strong title={currentTraceEvent.module_path}>
                    {currentTraceEvent.module_class || currentTraceEvent.module_path}
                  </strong>
                  <span>
                    seq {currentTraceEvent.sequence} · call {currentTraceEvent.call_index} ·{' '}
                    {currentTraceEvent.duration_ms === null
                      ? '—'
                      : `${currentTraceEvent.duration_ms.toFixed(2)} ms`}
                  </span>
                  <code>
                    {currentTraceEvent.inputs[0]?.shape
                      ? `[${currentTraceEvent.inputs[0].shape.join(', ')}]`
                      : '—'}{' '}
                    →{' '}
                    {currentTraceEvent.outputs[0]?.shape
                      ? `[${currentTraceEvent.outputs[0].shape.join(', ')}]`
                      : '—'}
                  </code>
                </div>
              )}
            </>
          )}
        </div>
      ) : showPlayback ? (
        <ScenePlaybackBar playback={playback} />
      ) : null}
    </div>
  );
}
