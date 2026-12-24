import { Check, Layers, Maximize2, RotateCcw, SlidersHorizontal, X } from 'lucide-react';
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
  layoutModelScene3D,
  type ModelSceneLayout,
  type SceneNodePlacement,
} from '../lib/modelScene3D';
import { orderedTopLevelNodes } from '../lib/modelInsight';
import type { FlowPlayback } from '../lib/useFlowPlayback';
import { useWorkspaceStore } from '../stores/workspaceStore';
import type { ModelIR, ModelNode } from '../types/model';
import { ScenePlaybackBar, StructureScene3D as CssStructureScene3D } from './StructureScene3D';

interface ThreeStructureSceneProps {
  ir: ModelIR;
  playback: FlowPlayback;
  diff?: DiffOverlay;
  showPlayback?: boolean;
}

type ScenePanel = 'layers' | 'appearance' | null;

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
const FIT_DIRECTION = new THREE.Vector3(0.72, 0.58, 1.28).normalize();

function disposeObjectTree(root: THREE.Object3D): void {
  root.traverse((object) => {
    const container = object as THREE.Object3D & { element?: HTMLElement };
    container.element?.remove?.();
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
  const origin = new THREE.Vector3(center[0], center[1], center[2]);
  const corners: THREE.Vector3[] = [];
  for (const signX of [-1, 1]) {
    for (const signY of [-1, 1]) {
      for (const signZ of [-1, 1]) {
        corners.push(
          origin
            .clone()
            .add(
              new THREE.Vector3(
                (signX * span[0]) / 2,
                (signY * span[1]) / 2,
                (signZ * span[2]) / 2,
              ),
            ),
        );
      }
    }
  }
  // Project the eight AABB corners, then iteratively recenter (NDC midpoint)
  // and rescale (a shallow graph's bounding sphere is far too conservative).
  const target = origin.clone();
  const tanHalfFov = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
  let distance = Math.max(8, layout.bounds.radius * 2.4);
  for (let pass = 0; pass < 3; pass += 1) {
    camera.position.copy(target).addScaledVector(FIT_DIRECTION, distance);
    camera.lookAt(target);
    camera.updateMatrixWorld(true);
    const projected = corners.map((corner) => corner.clone().project(camera));
    const xs = projected.map((point) => point.x);
    const ys = projected.map((point) => point.y);
    const minX = Math.min(...xs);
    const maxX = Math.max(...xs);
    const minY = Math.min(...ys);
    const maxY = Math.max(...ys);
    const offsetX = (minX + maxX) / 2;
    const offsetY = (minY + maxY) / 2;
    const right = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 0);
    const upward = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 1);
    const halfHeightAtTarget = tanHalfFov * distance;
    target.addScaledVector(right, offsetX * halfHeightAtTarget * camera.aspect);
    target.addScaledVector(upward, offsetY * halfHeightAtTarget);
    const fit = Math.max((maxX - minX) / 2, (maxY - minY) / 2) / 0.9;
    if (Number.isFinite(fit) && fit > 0) distance = Math.max(5, distance * fit);
  }
  camera.position.copy(target).addScaledVector(FIT_DIRECTION, distance);
  camera.lookAt(target);
  camera.near = Math.max(0.05, distance / 200);
  camera.far = Math.max(1200, distance * 8);
  camera.updateProjectionMatrix();
  controls.target.copy(target);
  controls.update();
}

function addEdge(
  content: THREE.Group,
  source: THREE.Group,
  target: THREE.Group,
  edgeId: string,
  selected: boolean,
  diffStatus: DiffStatus = 'unchanged',
): void {
  const start = source.position.clone();
  const end = target.position.clone();
  const direction = end.clone().sub(start);
  const length = direction.length();
  if (length < 0.001) return;
  direction.normalize();
  const curve = new THREE.CatmullRomCurve3([
    start.clone().addScaledVector(direction, 0.4),
    start
      .clone()
      .lerp(end, 0.5)
      .add(new THREE.Vector3(0, 0.55, 0.35)),
    end.clone().addScaledVector(direction, -0.5),
  ]);
  const points = curve.getPoints(22);
  const lineGeometry = new THREE.BufferGeometry().setFromPoints(points);
  const diffColor =
    diffStatus === 'unchanged' ? null : new THREE.Color(DIFF_STATUS_COLOR[diffStatus]);
  const lineMaterial = new THREE.LineBasicMaterial({
    color: diffColor ? diffColor.getHex() : selected ? 0x8be9ff : 0x4b97ed,
    transparent: true,
    opacity: diffColor ? 0.96 : selected ? 0.95 : 0.4,
    depthWrite: false,
  });
  const line = new THREE.Line(lineGeometry, lineMaterial);
  line.userData.edgeId = edgeId;
  line.userData.diffStatus = diffStatus;
  content.add(line);

  const arrowGeometry = new THREE.ConeGeometry(0.16, 0.44, 8);
  const arrowMaterial = new THREE.MeshBasicMaterial({
    color: diffColor ? diffColor.getHex() : selected ? 0xb5f5ff : 0x70b8ff,
    transparent: true,
    opacity: diffColor ? 0.96 : selected ? 1 : 0.72,
    depthWrite: false,
  });
  const arrow = new THREE.Mesh(arrowGeometry, arrowMaterial);
  arrow.position.copy(end).addScaledVector(direction, -0.56);
  arrow.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), direction);
  content.add(arrow);
}

function createLabel(
  placement: SceneNodePlacement,
  selected: boolean,
  color: string,
  onSelect: () => void,
  onToggle: () => void,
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
  label.textContent = placement.node.name;
  label.title = `${placement.node.name} · ${placement.node.op_type}`;
  label.setAttribute('aria-label', `选择节点 ${placement.node.name}`);
  label.style.setProperty('--node-color', color);
  if (placement.node.kind === 'module') {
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

export function ThreeStructureScene({
  ir,
  playback,
  diff,
  showPlayback = true,
}: ThreeStructureSceneProps) {
  const selectedNodeId = useWorkspaceStore((state) => state.selectedNodeId);
  const expandedModules = useWorkspaceStore((state) => state.expandedModules);
  const byId = useMemo(() => new Map(ir.nodes.map((node) => [node.id, node])), [ir]);
  const rootNodes = useMemo(() => orderedTopLevelNodes(ir), [ir]);

  const [panel, setPanel] = useState<ScenePanel>(null);
  const [hiddenRootIds, setHiddenRootIds] = useState<Set<string>>(() => new Set());
  const [layerSpacing, setLayerSpacing] = useState(DEFAULT_LAYER_SPACING);
  const [nodeOpacity, setNodeOpacity] = useState(0.56);
  const [showEdges, setShowEdges] = useState(true);
  const [colorOverrides, setColorOverrides] = useState<Record<string, string>>({});
  const [webglFailed, setWebglFailed] = useState(false);

  const hostRef = useRef<HTMLDivElement>(null);
  const sceneRootRef = useRef<HTMLDivElement>(null);
  const runtimeRef = useRef<ThreeRuntime | null>(null);
  const shouldFitRef = useRef(true);

  const layout = useMemo(
    () =>
      layoutModelScene3D(ir, expandedModules, {
        layerSpacing,
        hiddenRootIds,
      }),
    [ir, expandedModules, layerSpacing, hiddenRootIds],
  );

  const selectedNode = selectedNodeId ? byId.get(selectedNodeId) : undefined;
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
    renderer.setClearColor(0x06162c, 0);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    host.appendChild(renderer.domElement);

    const labelRenderer = new CSS2DRenderer();
    labelRenderer.domElement.className = 'scene3d-three__labels';
    host.appendChild(labelRenderer.domElement);

    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x06162c, 0.0062);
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

    scene.add(new THREE.HemisphereLight(0x9ddcff, 0x081426, 1.55));
    const keyLight = new THREE.DirectionalLight(0x9ad9ff, 2.35);
    keyLight.position.set(10, 18, 14);
    scene.add(keyLight);
    const rimLight = new THREE.DirectionalLight(0x8c7cff, 1.3);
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
        color: 0x4f9ee9,
        size: 0.055,
        transparent: true,
        opacity: 0.5,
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
      if (node) toggleNode(node);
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
  }, [byId, ir]);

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
    for (const placement of layout.nodes) {
      const { node, position, size } = placement;
      const diffStatus = diff?.nodeStatus[node.id] ?? 'unchanged';
      const color =
        diffStatus === 'unchanged'
          ? nodeColor(node, colorOverrides)
          : DIFF_STATUS_COLOR[diffStatus];
      const colorValue = new THREE.Color(color);
      const selected = node.id === selectedNodeId;
      const group = new THREE.Group();
      group.name = `node:${node.id}`;
      group.userData.nodeId = node.id;
      group.position.set(position[0], position[1], position[2]);

      const geometry = nodeGeometry(placement);
      const material = new THREE.MeshStandardMaterial({
        color: colorValue.clone().multiplyScalar(0.58),
        emissive: colorValue,
        emissiveIntensity: selected ? 0.48 : diffStatus === 'unchanged' ? 0.12 : 0.34,
        metalness: 0.3,
        roughness: 0.34,
        transparent: true,
        opacity: Math.min(1, selected ? nodeOpacity + 0.22 : nodeOpacity),
        depthWrite: nodeOpacity > 0.72,
      });
      const mesh = new THREE.Mesh(geometry, material);
      mesh.userData.nodeId = node.id;
      mesh.scale.setScalar(selected ? 1.055 : 1);
      group.add(mesh);

      const edgeGeometry = new THREE.EdgesGeometry(geometry);
      const edgeMaterial = new THREE.LineBasicMaterial({
        color: colorValue.clone().lerp(new THREE.Color(0xffffff), selected ? 0.5 : 0.24),
        transparent: true,
        opacity: selected ? 1 : 0.62,
        depthWrite: false,
      });
      group.add(new THREE.LineSegments(edgeGeometry, edgeMaterial));

      if (selected) {
        const haloGeometry = new THREE.EdgesGeometry(geometry);
        const halo = new THREE.LineSegments(
          haloGeometry,
          new THREE.LineBasicMaterial({
            color: 0xbaf3ff,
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
          shouldFitRef.current = true;
          useWorkspaceStore.getState().selectNode(node.id);
          useWorkspaceStore.getState().toggleModule(node.id);
        },
      );
      const label = new CSS2DObject(labelElement);
      label.position.set(0, size.height / 2 + 0.46, 0);
      group.add(label);
      if (diffStatus !== 'unchanged') {
        labelElement.classList.add(`is-diff-${diffStatus}`);
        labelElement.dataset.diffStatus = diffStatus;
        labelElement.title = `${labelElement.title} · ${diffStatus}`;
      }
      content.add(group);
      nodeGroups.set(node.id, group);
      labelByNode.set(node.id, labelElement);
    }
    runtime.labelByNode = labelByNode;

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
          edge.source === selectedNodeId || edge.target === selectedNodeId,
          visibleEdgeDiff?.[edge.id] ?? 'unchanged',
        );
      }
    }

    if (shouldFitRef.current) {
      fitCamera(runtime, layout);
      shouldFitRef.current = false;
    }
  }, [colorOverrides, diff, layout, nodeOpacity, selectedNodeId, showEdges, visibleEdgeDiff]);

  if (webglFailed) {
    return <CssStructureScene3D ir={ir} playback={playback} />;
  }

  const tooManyNodes = layout.nodes.length > MAX_THREE_NODES;
  const tooManyRoots = rootNodes.length > 80;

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
    if (sceneRootRef.current?.requestFullscreen) {
      void sceneRootRef.current.requestFullscreen().catch(() => undefined);
    }
  }

  return (
    <div
      className={`scene3d scene3d--three${layout.nodes.length > 12 ? ' scene3d--label-quiet' : ''}`}
      ref={sceneRootRef}
      data-layout-nodes={layout.nodes.length}
      data-layout-layers={layout.layerCount}
      data-layer-spacing={layerSpacing.toFixed(2)}
      data-hidden-roots={hiddenRootIds.size}
      data-node-opacity={nodeOpacity.toFixed(2)}
      data-show-edges={showEdges ? '1' : '0'}
      data-diff-enabled={diff ? 'true' : 'false'}
    >
      <div className="scene3d-three__viewport" ref={hostRef} />

      <div className="scene3d-three__hud">
        <span className="scene3d-three__eyebrow">THREE.JS · FX 3D</span>
        <strong>
          {layout.nodes.length} 节点 · {layout.layerCount} 层 · {layout.roots.length} 分组
        </strong>
        <span>拖动旋转 · 滚轮缩放 · 右键平移 · 双击模块展开</span>
        {expandedAncestor && (
          <button
            type="button"
            className="scene3d-three__up"
            onClick={collapseExpandedAncestor}
            aria-label={`返回上层，收起 ${expandedAncestor.name}`}
          >
            ↑ 返回上层 · {expandedAncestor.name}
          </button>
        )}
      </div>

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
        <button type="button" aria-label="重置视角" title="重置视角" onClick={resetView}>
          <RotateCcw size={17} />
        </button>
        <button
          type="button"
          aria-label="全屏查看结构"
          title="全屏查看结构"
          onClick={openFullscreen}
        >
          <Maximize2 size={17} />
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
                  {node.kind === 'io' ? (node.io_role === 'input' ? '输入' : '输出') : node.op_type}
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

      {showPlayback && <ScenePlaybackBar playback={playback} />}
    </div>
  );
}
