import fs from 'node:fs'
import path from 'node:path'

const root = path.resolve(process.cwd(), '..')
const read = name => JSON.parse(fs.readFileSync(new URL(`../src/content/${name}.json`, import.meta.url), 'utf8'))

const projects = read('projects')
const experiments = read('experiments')
const models = read('models')
const notes = read('notes')

const assertUnique = (records, kind) => {
  const ids = records.map(record => record.id)
  if (new Set(ids).size !== ids.length) throw new Error(`${kind} contains duplicate IDs`)
}

const assertSourceExists = (record, field) => {
  if (!record[field]) return
  const target = path.join(root, record[field])
  if (!fs.existsSync(target)) throw new Error(`Missing source for ${record.id}: ${record[field]}`)
}

assertUnique(projects, 'projects')
assertUnique(experiments, 'experiments')
assertUnique(models, 'models')
assertUnique(notes, 'notes')

projects.forEach(project => assertSourceExists(project, 'source_path'))
experiments.forEach(experiment => assertSourceExists(experiment, 'source_path'))
models.forEach(model => {
  assertSourceExists(model, 'implementation_path')
  assertSourceExists(model, 'model_artifact')
})
notes.forEach(note => assertSourceExists(note, 'source_path'))

const experimentIds = new Set(experiments.map(experiment => experiment.id))
const modelIds = new Set(models.map(model => model.id))

for (const project of projects) {
  for (const experimentId of project.related_experiments) {
    if (!experimentIds.has(experimentId)) throw new Error(`Unknown experiment relation ${experimentId} in ${project.id}`)
  }
  for (const modelId of project.related_models) {
    if (!modelIds.has(modelId)) throw new Error(`Unknown model relation ${modelId} in ${project.id}`)
  }
}

console.log(`Validated ${projects.length} projects, ${experiments.length} experiments, ${models.length} models, and ${notes.length} notes.`)
