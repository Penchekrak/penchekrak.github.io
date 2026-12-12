import * as THREE from 'three';
import { CONFIG } from './gameplay.mjs';
import { colors } from './display.js';

const burstSize = 60;

function voxelGeometry() {
	// Shade each pair of faces differently so the spin reads even in flat light.
	const box = new THREE.BoxGeometry();
	const normals = box.attributes.normal;
	const shades = new THREE.BufferAttribute(new Float32Array(normals.count * 3), 3);
	for (let i = 0; i < normals.count; i++) {
		const light = normals.getX(i) ? 0.55 : normals.getY(i) ? 0.8 : 1.1;
		shades.setXYZ(i, light, light, light);
	}
	box.setAttribute('color', shades);
	return box;
}

export class EffectsManager {
	constructor(sceneManager) {
		this.reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
		this.sounds = [];
		this.arcade = sceneManager.arcadeMesh;
		this.rest = this.arcade.position.clone();
		this.sparks = [];
		this.rings = [];
		this.shards = [];
		this.shake = 0;
		this.soundDelay = 0;

		const screen = sceneManager.scene.getObjectByName('screen_glass');
		screen.geometry.computeBoundingBox();
		this.bounds = screen.geometry.boundingBox;
		this.instance = new THREE.Object3D();
		this.debris = new THREE.InstancedMesh(
			voxelGeometry(), new THREE.MeshBasicMaterial({ vertexColors: true }), burstSize * 2
		);
		this.debris.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
		this.debris.count = 0;
		this.debris.frustumCulled = false;
		this.debris.raycast = () => {};
		this.debris.layers.mask = screen.layers.mask;
		screen.add(this.debris);
	}

	get active() {
		return this.shake > 0 || this.rings.length > 0 || this.sparks.length > 0 || this.shards.length > 0;
	}

	enableAudio() {
		if (!window.AudioContext) return;
		if (!this.audio) {
			try {
				this.audio = new AudioContext();
			} catch {
				// Some mobile browsers limit the number of active audio contexts.
				return;
			}
			for (let i = 0; i <= 8; i++) {
				const name = i === 0 ? 'bam' : `piu${i}`;
				fetch(`resources/${name}.mp3`)
					.then(response => response.arrayBuffer())
					.then(bytes => this.audio.decodeAudioData(bytes))
					.then(buffer => { this.sounds[i] = buffer; })
					.catch(() => { /* A missing sound shouldn't interrupt play. */ });
			}
		}
		if (this.audio.state === 'suspended') this.audio.resume().catch(() => {});
	}

	play(index) {
		const buffer = this.sounds[index];
		if (!buffer || this.audio.state !== 'running') return;
		const source = this.audio.createBufferSource();
		source.buffer = buffer;
		source.connect(this.audio.destination);
		source.start();
	}

	fire() {
		if (this.soundDelay > 0) return;
		this.play(1 + Math.floor(Math.random() * 8));
		this.soundDelay = 0.1;
	}

	gameOver(score) {
		fetch('/score', {
			method: 'POST', headers: { 'Content-Type': 'application/json' },
			body: JSON.stringify({ score })
		}).catch(() => { /* Score submission is optional when offline. */ });
	}

	burst(x, y, type, big) {
		const color = colors[type];
		this.rings.push({ x, y, color, age: 0, big });
		for (let i = 0; i < (this.reduced ? 3 : big ? 28 : 10); i++) {
			const angle = Math.random() * 2 * Math.PI;
			const speed = 35 + Math.random() * 145;
			this.sparks.push({
				x, y, vx: Math.cos(angle) * speed, vy: Math.sin(angle) * speed,
				life: 0.2 + Math.random() * 0.25, color: i % 3 ? color : '#fff'
			});
		}
		if (!big) return;
		this.play(0);
		if (this.reduced) return;
		this.shake = 0.2;
		// The glass UVs run left-to-right and top-to-bottom. Spawn just in
		// front of its curved face, then fling the voxels toward the player.
		const { min, max } = this.bounds;
		const origin = new THREE.Vector3(
			THREE.MathUtils.lerp(min.x, max.x, x / CONFIG.canvas.width),
			THREE.MathUtils.lerp(max.y, min.y, y / CONFIG.canvas.height),
			max.z + 0.003
		);
		const palette = [color, color, '#fff7c2', '#ffac32', '#4ceaff'].map(c => new THREE.Color(c));
		for (let i = 0; i < burstSize; i++) {
			const angle = (i + Math.random()) * 2 * Math.PI / burstSize;
			const speed = 0.18 + Math.random() * 0.35;
			this.shards.push({
				position: origin.clone(), color: palette[i % palette.length],
				vx: Math.cos(angle) * speed, vy: Math.sin(angle) * speed + 0.13,
				vz: 0.1 + Math.random() * 0.23, spin: Math.random() * 16 - 8,
				size: 0.002 + Math.random() * 0.004, life: 0.55 + Math.random() * 0.38
			});
		}
		const capacity = this.debris.instanceMatrix.count;
		if (this.shards.length > capacity) this.shards.splice(0, this.shards.length - capacity);
	}

	update(dt) {
		this.soundDelay -= dt;
		if (this.shake > 0) {
			this.shake = Math.max(0, this.shake - dt);
			this.arcade.position.copy(this.rest);
			this.arcade.position.x += Math.sin(this.shake * 120) * this.shake * 0.009;
			this.arcade.position.y += Math.sin(this.shake * 90) * this.shake * 0.006;
		}
		for (let i = this.rings.length - 1; i >= 0; i--) {
			if ((this.rings[i].age += dt) > 0.3) this.rings.splice(i, 1);
		}
		for (let i = this.sparks.length - 1; i >= 0; i--) {
			const p = this.sparks[i];
			p.x += p.vx * dt;
			p.y += p.vy * dt;
			p.vy += 240 * dt;
			if ((p.life -= dt) <= 0) this.sparks.splice(i, 1);
		}
		if (!this.shards.length) return;
		const mesh = this.debris;
		const obj = this.instance;
		mesh.count = 0;
		for (let i = this.shards.length - 1; i >= 0; i--) {
			const p = this.shards[i];
			p.life -= dt;
			if (p.life <= 0) {
				this.shards.splice(i, 1);
				continue;
			}
			p.vy -= 0.93 * dt;
			p.position.x += p.vx * dt;
			p.position.y += p.vy * dt;
			p.position.z += p.vz * dt;
			const size = p.size * Math.min(1, p.life * 3);
			obj.position.copy(p.position);
			obj.scale.set(size * 1.6, size, size);
			obj.rotation.set(p.spin * p.life, p.life * 7, p.spin);
			obj.updateMatrix();
			mesh.setMatrixAt(mesh.count, obj.matrix);
			mesh.setColorAt(mesh.count++, p.color);
		}
		mesh.instanceMatrix.needsUpdate = true;
		if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
	}

	draw(ctx) {
		ctx.save();
		for (const ring of this.rings) {
			const progress = ring.age / 0.3;
			const radius = 6 + progress * (ring.big ? 68 : 24);
			ctx.strokeStyle = ring.color;
			ctx.lineWidth = 5 - 4 * progress;
			ctx.globalAlpha = 1 - progress;
			ctx.beginPath();
			ctx.ellipse(ring.x, ring.y, radius, radius * 1.35, 0, 0, Math.PI * 2);
			ctx.stroke();
		}
		for (const p of this.sparks) {
			ctx.globalAlpha = Math.min(1, p.life * 5);
			ctx.fillStyle = p.color;
			ctx.fillRect(p.x, p.y, 2 + 8 * p.life, 2 + 8 * p.life);
		}
		ctx.restore();
	}
}
